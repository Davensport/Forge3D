"""Artist-facing Interactive Component Workspace Panel for Milestone 4.5A.

Provides intuitive controls for:
  - Universal component hierarchy, isolation, visibility, and version save/reopen
  - Interactive 3D region selection (Cut Plane, Bounding Box, Surface Brush, Connected Part)
  - Protected & excluded region management with viewport overlay previews
  - Component reference provenance (Dedicated Hi-Res vs Auto-Crop)
  - Independent regional generation via installed Hunyuan3D-2mv & external mesh import
  - Candidate inspection, comparison, and interface/floater auditing
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forge3d.components.coords import normal_from_pitch_yaw_deg, pitch_yaw_deg_from_normal
from forge3d.components.regional_refs import resolve_effective_component_references
from forge3d.components.schemas import (
    AssemblyGraph,
    AssemblySafetyReport,
    ComponentCandidateRecord,
    ComponentNode,
    FitTransformSpec,
    RegionCutSpec,
)
from forge3d.config.settings import AppSettings
from forge3d.inspection.schemas import ReferenceProvenance
from forge3d.project.manager import ProjectManager
from forge3d.ui.theme import ACCENT_EMERALD, ACCENT_TEAL, TEXT_MUTED, WARN_AMBER


class _RefThumbTile(QLabel):
    """Compact component reference thumbnail showing slot, resolution, and provenance badge."""

    clicked = Signal(str)  # slot

    def __init__(self, slot: str, parent=None) -> None:
        super().__init__(parent)
        self.slot = slot
        self._pm: QPixmap | None = None
        self._badge = "—"
        self._badge_color = QColor(125, 136, 150)
        self._res_text = ""
        self.setMinimumSize(64, 72)
        self.setMaximumHeight(82)
        self.setStyleSheet("background:#14161A; border:1px solid #2E343D; border-radius:4px;")
        self.setToolTip(f"Click to replace {slot.title()} reference")

    def mousePressEvent(self, _ev) -> None:
        self.clicked.emit(self.slot)

    def set_data(self, path: str = "", width: int = 0, height: int = 0, provenance: ReferenceProvenance | None = None) -> None:
        if path and Path(path).exists():
            pm = QPixmap(path)
            self._pm = pm if not pm.isNull() else None
        else:
            self._pm = None
        self._res_text = f"{width}×{height}" if (width and height) else ""
        if provenance == ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE:
            self._badge = "DED"
            self._badge_color = QColor(56, 193, 114)
        elif provenance == ReferenceProvenance.ORIGINAL_FULL_REFERENCE:
            self._badge = "FULL"
            self._badge_color = QColor(93, 169, 233)
        elif provenance == ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE:
            self._badge = "CROP"
            self._badge_color = QColor(235, 178, 70)
        else:
            self._badge = "—"
            self._badge_color = QColor(125, 136, 150)
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        if self._pm is not None:
            sc = self._pm.scaled(
                max(1, self.width() - 4),
                max(1, self.height() - 28),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (self.width() - sc.width()) // 2
            oy = 12 + (self.height() - 28 - sc.height()) // 2
            p.drawPixmap(ox, oy, sc)
        else:
            p.setPen(QColor(100, 110, 124))
            p.drawText(self.rect().adjusted(0, 10, 0, -14), Qt.AlignmentFlag.AlignCenter, "Empty")

        p.setPen(QColor(195, 204, 214))
        p.drawText(4, 11, self.slot[:1].upper())
        p.setPen(self._badge_color)
        p.drawText(self.width() - 34, 11, self._badge)
        p.setPen(QColor(150, 160, 172))
        p.drawText(4, self.height() - 4, self._res_text or self.slot.title())
        p.end()


class ComponentsPanel(QWidget):
    """Right-dock interactive Components Workspace."""

    component_selected = Signal(str)                     # component_id
    isolate_requested = Signal(str)                      # component_id
    show_all_requested = Signal()
    toggle_visible_requested = Signal(str)               # component_id
    save_version_requested = Signal(str, str)            # component_id, label
    reopen_version_requested = Signal(str, str)          # component_id, version_id
    restore_original_requested = Signal()

    cut_spec_changed = Signal(object)                    # RegionCutSpec
    pick_mode_toggled = Signal(bool)
    preview_region_requested = Signal(object)            # RegionCutSpec
    extract_component_requested = Signal(str, str, str, object)  # name, role_tag, assembly_mode, RegionCutSpec

    add_dedicated_refs_requested = Signal(str)           # component_id
    auto_crop_refs_requested = Signal(str)               # component_id
    replace_ref_slot_requested = Signal(str, str)        # component_id, slot
    clear_refs_requested = Signal(str)                   # component_id

    generate_candidates_requested = Signal(str, dict)    # component_id, params_dict
    cancel_generation_requested = Signal()
    import_external_candidate_requested = Signal(str)    # component_id
    load_candidate_requested = Signal(str, str)          # component_id, candidate_id
    compare_candidate_requested = Signal(str, str)       # component_id, candidate_id
    analyze_candidate_requested = Signal(str, str)       # component_id, candidate_id
    activate_candidate_requested = Signal(str, str)      # component_id, candidate_id

    # Phase 4.5B: Fitting, Rigid Socket Assembly, Localized Seam Integration & Sync/Export
    auto_fit_requested = Signal(str, str)                # component_id, candidate_id
    fit_override_changed = Signal(str, str, object)      # component_id, candidate_id, FitTransformSpec
    undo_fit_requested = Signal(str)                     # component_id
    reset_fit_requested = Signal(str)                    # component_id
    ghost_original_toggled = Signal(bool)
    prepare_candidate_requested = Signal(str, str)       # component_id, candidate_id
    attach_socket_requested = Signal(str, str)           # component_id, candidate_id
    swap_socket_requested = Signal(str, str)             # component_id, candidate_id
    detach_socket_requested = Signal(str)                # component_id
    pivot_angle_changed = Signal(str, float)             # component_id, angle_deg
    preview_seam_requested = Signal(str, str)            # component_id, candidate_id
    accept_assembly_requested = Signal(str)              # component_id
    reject_assembly_requested = Signal(str)              # component_id
    sync_assembly_blender_requested = Signal()
    export_modular_glb_requested = Signal()

    # Universal Modular Generation, Identification, Preview & Library controls
    auto_detect_components_requested = Signal()
    exploded_preview_requested = Signal(float)           # 0.0 .. 1.0
    articulation_preview_requested = Signal(float)       # 0.0 .. 1.0
    toggle_lock_requested = Signal(str)                  # component_id
    save_component_library_requested = Signal(str)       # component_id
    replace_from_library_requested = Signal(str)         # component_id
    assign_material_profile_requested = Signal(str, str) # component_id, material_kind
    assign_strategy_requested = Signal(str, str)         # component_id, reconstruction_strategy
    regenerate_component_requested = Signal(str, str)    # component_id, strategy
    rollback_component_requested = Signal(str)           # component_id
    compare_before_after_requested = Signal()
    inspect_masks_requested = Signal(str)                # component_id
    make_unique_requested = Signal(str)                  # component_id
    replace_all_matching_requested = Signal(str)         # component_id
    export_single_component_requested = Signal(str)      # component_id
    inspect_component_godot_requested = Signal(str)      # component_id

    def __init__(self, settings: AppSettings | None = None, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings or AppSettings()
        self._project: ProjectManager | None = None
        self._graph: AssemblyGraph | None = None
        self._selected_component_id: str = ""
        self._protected_aabbs: list[dict[str, Any]] = []
        self._updating_controls = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.viewport().setObjectName("scrollViewport")

        host = QWidget()
        host.setObjectName("scrollHost")
        v = QVBoxLayout(host)
        v.setContentsMargins(6, 8, 6, 8)
        v.setSpacing(8)

        # Header + Original Integrity Badge
        hdr = QHBoxLayout()
        title = QLabel("COMPONENTS")
        title.setObjectName("sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.integrity_pill = QLabel("No Asset")
        self.integrity_pill.setStyleSheet(
            f"background:#23272D; border:1px solid {TEXT_MUTED}; border-radius:9px; "
            f"padding:2px 6px; font-size:7.2pt; color:{TEXT_MUTED};"
        )
        hdr.addWidget(self.integrity_pill)
        v.addLayout(hdr)

        # --- Section 1: Component Hierarchy ---
        hgrp = QGroupBox("Asset Hierarchy")
        hv = QVBoxLayout(hgrp)
        hv.setSpacing(5)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Part", "Mode", "Status"])
        self.tree.setIndentation(11)
        self.tree.setColumnWidth(1, 56)
        self.tree.setColumnWidth(2, 54)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.setMinimumHeight(145)
        self.tree.setMaximumHeight(215)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection_changed)
        hv.addWidget(self.tree)

        hbtn1 = QHBoxLayout()
        hbtn1.setSpacing(3)
        self.isolate_btn = QPushButton("Isolate")
        self.show_all_btn = QPushButton("Show All")
        self.vis_btn = QPushButton("Hide/Show")
        self.restore_orig_btn = QPushButton("Original")
        for b in (self.isolate_btn, self.show_all_btn, self.vis_btn, self.restore_orig_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.8pt;")
            hbtn1.addWidget(b)
        self.isolate_btn.clicked.connect(self._on_isolate_clicked)
        self.show_all_btn.clicked.connect(self.show_all_requested.emit)
        self.vis_btn.clicked.connect(self._on_toggle_vis_clicked)
        self.restore_orig_btn.clicked.connect(self.restore_original_requested.emit)
        hv.addLayout(hbtn1)

        hbtn2 = QHBoxLayout()
        hbtn2.setSpacing(3)
        self.save_ver_btn = QPushButton("Save Version…")
        self.version_combo = QComboBox()
        self.version_combo.setMinimumWidth(85)
        self.reopen_ver_btn = QPushButton("Reopen")
        self.save_ver_btn.setStyleSheet("padding:2px 6px; font-size:7.8pt;")
        self.reopen_ver_btn.setStyleSheet("padding:2px 6px; font-size:7.8pt;")
        self.save_ver_btn.clicked.connect(self._on_save_version)
        self.reopen_ver_btn.clicked.connect(self._on_reopen_version)
        hbtn2.addWidget(self.save_ver_btn)
        hbtn2.addWidget(self.version_combo, 1)
        hbtn2.addWidget(self.reopen_ver_btn)
        hv.addLayout(hbtn2)
        v.addWidget(hgrp)

        # --- Section 2: Region Selection & Extraction ---
        sgrp = QGroupBox("Select && Extract Region")
        sv = QVBoxLayout(sgrp)
        sv.setSpacing(5)

        meta_form = QFormLayout()
        meta_form.setSpacing(4)
        self.comp_name_edit = QLineEdit("Head")
        self.comp_name_edit.setPlaceholderText("e.g., Head, Front Lock, Door Leaf")
        self.role_tag_edit = QLineEdit("head")
        self.role_tag_edit.setPlaceholderText("e.g., head, lock, lid, blade, wheel")
        self.assembly_mode_combo = QComboBox()
        self.assembly_mode_combo.addItem("Rigid Socket (No Welding)", "rigid_socket")
        self.assembly_mode_combo.addItem("Seam-Integrated (Phase 4.5B)", "seam_merge")
        self.selection_mode_combo = QComboBox()
        self.selection_mode_combo.addItem("Cut Plane (Oriented)", "oriented_plane")
        self.selection_mode_combo.addItem("Bounding Box (Oriented)", "oriented_box")
        self.selection_mode_combo.addItem("Surface Brush (Geodesic)", "geodesic_seed_radius")
        self.selection_mode_combo.addItem("Connected Part", "connected_component")
        self.selection_mode_combo.currentIndexChanged.connect(self._on_selection_mode_changed)

        meta_form.addRow("Name:", self.comp_name_edit)
        meta_form.addRow("Role Tag:", self.role_tag_edit)
        meta_form.addRow("Attach Mode:", self.assembly_mode_combo)
        meta_form.addRow("Method:", self.selection_mode_combo)
        sv.addLayout(meta_form)

        # Pick point toggle + position
        pick_row = QHBoxLayout()
        self.pick_btn = QPushButton("Pick Point on Mesh")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setStyleSheet("padding:3px 7px; font-size:7.9pt;")
        self.pick_btn.toggled.connect(self.pick_mode_toggled.emit)
        pick_row.addWidget(self.pick_btn)
        self.flip_side_chk = QCheckBox("Flip Side")
        self.flip_side_chk.toggled.connect(self._emit_cut_spec)
        pick_row.addWidget(self.flip_side_chk)
        self.primary_only_chk = QCheckBox("Primary Island")
        self.primary_only_chk.setChecked(True)
        self.primary_only_chk.toggled.connect(self._emit_cut_spec)
        pick_row.addWidget(self.primary_only_chk)
        sv.addLayout(pick_row)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(3)
        pos_row.addWidget(QLabel("Pos:"))
        self.pos_x = self._make_spin(-5.0, 5.0, 0.0, 0.02)
        self.pos_y = self._make_spin(-5.0, 5.0, 0.0, 0.02)
        self.pos_z = self._make_spin(-5.0, 5.0, 0.5, 0.02)
        for sp in (self.pos_x, self.pos_y, self.pos_z):
            sp.valueChanged.connect(self._emit_cut_spec)
            pos_row.addWidget(sp, 1)
        sv.addLayout(pos_row)

        self.rot_widget = QWidget()
        rot_row = QHBoxLayout(self.rot_widget)
        rot_row.setContentsMargins(0, 0, 0, 0)
        rot_row.setSpacing(3)
        rot_row.addWidget(QLabel("Tilt:"))
        self.rot_pitch = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        self.rot_yaw = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        self.rot_roll = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        for sp, tip in (
            (self.rot_pitch, "Pitch (tilts forward/back)"),
            (self.rot_yaw, "Yaw (rotates around vertical)"),
            (self.rot_roll, "Roll (box mode)"),
        ):
            sp.setToolTip(tip)
            sp.valueChanged.connect(self._emit_cut_spec)
            rot_row.addWidget(sp, 1)
        sv.addWidget(self.rot_widget)

        self.size_widget = QWidget()
        size_row = QHBoxLayout(self.size_widget)
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.setSpacing(3)
        size_row.addWidget(QLabel("Size:"))
        self.size_x = self._make_spin(0.02, 10.0, 0.6, 0.05)
        self.size_y = self._make_spin(0.02, 10.0, 0.6, 0.05)
        self.size_z = self._make_spin(0.02, 10.0, 0.6, 0.05)
        for sp in (self.size_x, self.size_y, self.size_z):
            sp.valueChanged.connect(self._emit_cut_spec)
            size_row.addWidget(sp, 1)
        sv.addWidget(self.size_widget)

        self.radius_widget = QWidget()
        rad_row = QHBoxLayout(self.radius_widget)
        rad_row.setContentsMargins(0, 0, 0, 0)
        rad_row.addWidget(QLabel("Brush Radius (% diag):"))
        self.radius_spin = self._make_spin(0.01, 0.80, 0.14, 0.01)
        self.radius_spin.valueChanged.connect(self._emit_cut_spec)
        rad_row.addWidget(self.radius_spin, 1)
        sv.addWidget(self.radius_widget)

        # Protected Regions mini-list
        prot_hdr = QHBoxLayout()
        prot_hdr.addWidget(QLabel("Protected Regions:"))
        prot_hdr.addStretch(1)
        self.prot_below_btn = QPushButton("+ Protect Below")
        self.prot_below_btn.setStyleSheet("padding:2px 5px; font-size:7.4pt;")
        self.prot_below_btn.clicked.connect(self._add_protect_below_plane)
        self.prot_clear_btn = QPushButton("Clear")
        self.prot_clear_btn.setStyleSheet("padding:2px 5px; font-size:7.4pt;")
        self.prot_clear_btn.clicked.connect(self._clear_protected)
        prot_hdr.addWidget(self.prot_below_btn)
        prot_hdr.addWidget(self.prot_clear_btn)
        sv.addLayout(prot_hdr)

        self.prot_list = QListWidget()
        self.prot_list.setMaximumHeight(54)
        sv.addWidget(self.prot_list)

        act_row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview Region")
        self.extract_btn = QPushButton("Extract Component")
        self.extract_btn.setObjectName("primaryBtn")
        self.preview_btn.clicked.connect(lambda: self.preview_region_requested.emit(self.build_cut_spec()))
        self.extract_btn.clicked.connect(self._on_extract_clicked)
        act_row.addWidget(self.preview_btn)
        act_row.addWidget(self.extract_btn)
        sv.addLayout(act_row)

        self.selection_status_lbl = QLabel("Adjust selection controls or click 'Pick Point on Mesh'.")
        self.selection_status_lbl.setObjectName("muted")
        self.selection_status_lbl.setWordWrap(True)
        sv.addWidget(self.selection_status_lbl)
        v.addWidget(sgrp)

        # --- Section 3: Component References ---
        rgrp = QGroupBox("Component References")
        rv = QVBoxLayout(rgrp)
        rv.setSpacing(5)
        rtop = QHBoxLayout()
        self.ref_prov_pill = QLabel("None")
        self.ref_prov_pill.setStyleSheet(
            f"background:#23272D; border:1px solid {TEXT_MUTED}; border-radius:8px; "
            f"padding:1px 7px; font-size:7.5pt; color:{TEXT_MUTED};"
        )
        rtop.addWidget(self.ref_prov_pill)
        rtop.addStretch(1)
        rv.addLayout(rtop)

        thumbs_row = QHBoxLayout()
        thumbs_row.setSpacing(4)
        self._ref_tiles: dict[str, _RefThumbTile] = {}
        for slot in ("front", "back", "left", "right"):
            tile = _RefThumbTile(slot)
            tile.clicked.connect(self._on_ref_tile_clicked)
            self._ref_tiles[slot] = tile
            thumbs_row.addWidget(tile, 1)
        rv.addLayout(thumbs_row)

        rbtn_row = QHBoxLayout()
        rbtn_row.setSpacing(3)
        self.add_ded_refs_btn = QPushButton("Add Dedicated…")
        self.auto_crop_btn = QPushButton("Auto-Crop")
        self.clear_refs_btn = QPushButton("Clear")
        for b in (self.add_ded_refs_btn, self.auto_crop_btn, self.clear_refs_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
            rbtn_row.addWidget(b)
        self.add_ded_refs_btn.clicked.connect(self._on_add_dedicated_refs)
        self.auto_crop_btn.clicked.connect(self._on_auto_crop_refs)
        self.clear_refs_btn.clicked.connect(self._on_clear_refs)
        rv.addLayout(rbtn_row)
        v.addWidget(rgrp)

        # --- Section 4: Regional Generation & Candidates ---
        ggrp = QGroupBox("Regional Generation & Candidates")
        gv = QVBoxLayout(ggrp)
        gv.setSpacing(5)

        gform = QFormLayout()
        gform.setSpacing(4)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Draft (256³, 20 steps)", "draft")
        self.preset_combo.addItem("Balanced (256³, 30 steps)", "balanced")
        self.preset_combo.addItem("High Detail (380³, 45 steps)", "high")
        self.preset_combo.addItem("Custom", "custom")
        self.preset_combo.setCurrentIndex(2)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self.res_combo = QComboBox()
        self.res_combo.addItem("256³", 256)
        self.res_combo.addItem("380³", 380)
        self.res_combo.setCurrentIndex(1)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(10, 75)
        self.steps_spin.setValue(45)

        seed_row = QHBoxLayout()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2147483646)
        self.seed_spin.setValue(42)
        rand_btn = QPushButton("Rand")
        rand_btn.setMaximumWidth(48)
        rand_btn.clicked.connect(lambda: self.seed_spin.setValue(random.randint(1, 999999)))
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(rand_btn)

        self.cand_count_spin = QSpinBox()
        self.cand_count_spin.setRange(1, 4)
        self.cand_count_spin.setValue(1)

        gform.addRow("Preset:", self.preset_combo)
        gform.addRow("Resolution:", self.res_combo)
        gform.addRow("Steps:", self.steps_spin)
        gform.addRow("Seed:", seed_row)
        gform.addRow("Candidates:", self.cand_count_spin)
        gv.addLayout(gform)

        gbtn = QHBoxLayout()
        self.gen_btn = QPushButton("Generate Candidates")
        self.gen_btn.setObjectName("primaryBtn")
        self.cancel_gen_btn = QPushButton("Cancel")
        self.cancel_gen_btn.setEnabled(False)
        self.gen_btn.clicked.connect(self._on_generate_clicked)
        self.cancel_gen_btn.clicked.connect(self.cancel_generation_requested.emit)
        gbtn.addWidget(self.gen_btn, 1)
        gbtn.addWidget(self.cancel_gen_btn)
        gv.addLayout(gbtn)

        self.import_ext_btn = QPushButton("Import External Component Mesh…")
        self.import_ext_btn.clicked.connect(self._on_import_external)
        gv.addWidget(self.import_ext_btn)

        self.gen_progress = QProgressBar()
        self.gen_progress.setMaximumHeight(14)
        self.gen_progress.setVisible(False)
        gv.addWidget(self.gen_progress)

        self.cand_list = QListWidget()
        self.cand_list.setMaximumHeight(120)
        gv.addWidget(self.cand_list)

        cbtn_row = QHBoxLayout()
        cbtn_row.setSpacing(3)
        self.cand_load_btn = QPushButton("Load")
        self.cand_cmp_btn = QPushButton("Compare")
        self.cand_audit_btn = QPushButton("Audit")
        self.cand_use_btn = QPushButton("Active")
        self.cand_use_btn.setToolTip("Set selected candidate as active")
        for b in (self.cand_load_btn, self.cand_cmp_btn, self.cand_audit_btn, self.cand_use_btn):
            b.setStyleSheet("padding:2px 5px; font-size:7.6pt;")
            cbtn_row.addWidget(b)
        self.cand_load_btn.clicked.connect(lambda: self._emit_cand_action(self.load_candidate_requested))
        self.cand_cmp_btn.clicked.connect(lambda: self._emit_cand_action(self.compare_candidate_requested))
        self.cand_audit_btn.clicked.connect(lambda: self._emit_cand_action(self.analyze_candidate_requested))
        self.cand_use_btn.clicked.connect(lambda: self._emit_cand_action(self.activate_candidate_requested))
        gv.addLayout(cbtn_row)

        self.cand_info_lbl = QLabel("")
        self.cand_info_lbl.setObjectName("muted")
        self.cand_info_lbl.setWordWrap(True)
        gv.addWidget(self.cand_info_lbl)
        v.addWidget(ggrp)

        # --- Section 5: Fit & Assemble (Milestone 4.5B) ---
        agrp = QGroupBox("Fit && Assemble")
        av = QVBoxLayout(agrp)
        av.setSpacing(5)

        state_row = QHBoxLayout()
        state_row.addWidget(QLabel("State:"))
        self.assembly_state_pill = QLabel("Original")
        self.assembly_state_pill.setStyleSheet(
            f"background:#23272D; border:1px solid {TEXT_MUTED}; border-radius:8px; "
            f"padding:1px 7px; font-size:7.4pt; color:{TEXT_MUTED};"
        )
        state_row.addWidget(self.assembly_state_pill)
        state_row.addStretch(1)
        self.ghost_orig_chk = QCheckBox("Ghost")
        self.ghost_orig_chk.setToolTip("Show ghosted original extracted component for comparison")
        self.ghost_orig_chk.toggled.connect(self.ghost_original_toggled.emit)
        state_row.addWidget(self.ghost_orig_chk)
        av.addLayout(state_row)

        fit_btn_row = QHBoxLayout()
        fit_btn_row.setSpacing(3)
        self.auto_fit_btn = QPushButton("Auto-Fit")
        self.undo_fit_btn = QPushButton("Undo")
        self.reset_fit_btn = QPushButton("Reset")
        for b in (self.auto_fit_btn, self.undo_fit_btn, self.reset_fit_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
            fit_btn_row.addWidget(b)
        self.auto_fit_btn.clicked.connect(lambda: self._emit_cand_action(self.auto_fit_requested))
        self.undo_fit_btn.clicked.connect(self._on_undo_fit_clicked)
        self.reset_fit_btn.clicked.connect(self._on_reset_fit_clicked)
        av.addLayout(fit_btn_row)

        foff_row = QHBoxLayout()
        foff_row.setSpacing(3)
        foff_row.addWidget(QLabel("Offset:"))
        self.fit_off_x = self._make_spin(-5.0, 5.0, 0.0, 0.01)
        self.fit_off_y = self._make_spin(-5.0, 5.0, 0.0, 0.01)
        self.fit_off_z = self._make_spin(-5.0, 5.0, 0.0, 0.01)
        for sp in (self.fit_off_x, self.fit_off_y, self.fit_off_z):
            foff_row.addWidget(sp, 1)
        av.addLayout(foff_row)

        frot_row = QHBoxLayout()
        frot_row.setSpacing(3)
        frot_row.addWidget(QLabel("Rot:"))
        self.fit_rot_x = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        self.fit_rot_y = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        self.fit_rot_z = self._make_spin(-180.0, 180.0, 0.0, 2.0, decimals=1)
        for sp in (self.fit_rot_x, self.fit_rot_y, self.fit_rot_z):
            frot_row.addWidget(sp, 1)
        av.addLayout(frot_row)

        fscl_row = QHBoxLayout()
        fscl_row.setSpacing(4)
        fscl_row.addWidget(QLabel("Scale:"))
        self.fit_scale_spin = self._make_spin(0.05, 10.0, 1.0, 0.02, decimals=3)
        self.fit_align_normal_chk = QCheckBox("Align")
        self.fit_align_normal_chk.setToolTip("Align component interface axis to socket normal")
        self.fit_align_normal_chk.setChecked(True)
        self.fit_match_diam_chk = QCheckBox("Diam")
        self.fit_match_diam_chk.setToolTip("Scale uniformly to match socket interface diameter")
        fscl_row.addWidget(self.fit_scale_spin, 1)
        fscl_row.addWidget(self.fit_align_normal_chk)
        fscl_row.addWidget(self.fit_match_diam_chk)
        av.addLayout(fscl_row)

        self.apply_fit_btn = QPushButton("Update Fit Preview")
        self.apply_fit_btn.setStyleSheet("padding:2px 6px; font-size:7.8pt;")
        self.apply_fit_btn.clicked.connect(self._on_apply_fit_override)
        av.addWidget(self.apply_fit_btn)

        # Mode 1: Rigid Socket Assembly controls
        self.rigid_mode_group = QGroupBox("Rigid Socket (No Welding)")
        rmv = QVBoxLayout(self.rigid_mode_group)
        rmv.setSpacing(4)
        rbtn = QHBoxLayout()
        rbtn.setSpacing(3)
        self.attach_socket_btn = QPushButton("Attach")
        self.swap_socket_btn = QPushButton("Swap")
        self.detach_socket_btn = QPushButton("Detach")
        for b in (self.attach_socket_btn, self.swap_socket_btn, self.detach_socket_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
            rbtn.addWidget(b)
        self.attach_socket_btn.clicked.connect(lambda: self._emit_cand_or_active_action(self.attach_socket_requested))
        self.swap_socket_btn.clicked.connect(lambda: self._emit_cand_or_active_action(self.swap_socket_requested))
        self.detach_socket_btn.clicked.connect(self._on_detach_socket_clicked)
        rmv.addLayout(rbtn)

        piv_row = QHBoxLayout()
        piv_row.setSpacing(4)
        piv_row.addWidget(QLabel("Pivot °:"))
        self.pivot_slider = QSlider(Qt.Orientation.Horizontal)
        self.pivot_slider.setRange(-120, 120)
        self.pivot_slider.setValue(0)
        self.pivot_spin = self._make_spin(-120.0, 120.0, 0.0, 5.0, decimals=1)
        self.pivot_spin.setMaximumWidth(62)
        self.pivot_slider.valueChanged.connect(self._on_pivot_slider_changed)
        self.pivot_spin.valueChanged.connect(self._on_pivot_spin_changed)
        piv_row.addWidget(self.pivot_slider, 1)
        piv_row.addWidget(self.pivot_spin)
        rmv.addLayout(piv_row)

        self.clearance_lbl = QLabel("Clearance: —")
        self.clearance_lbl.setObjectName("muted")
        self.clearance_lbl.setWordWrap(True)
        rmv.addWidget(self.clearance_lbl)
        av.addWidget(self.rigid_mode_group)

        # Mode 2: Localized Seam Integration controls
        self.seam_mode_group = QGroupBox("Seam Integration (Collar Band)")
        smv = QVBoxLayout(self.seam_mode_group)
        smv.setSpacing(4)
        sbtn1 = QHBoxLayout()
        sbtn1.setSpacing(3)
        self.prepare_cand_btn = QPushButton("Prepare")
        self.preview_seam_btn = QPushButton("Preview Seam")
        self.preview_seam_btn.setObjectName("primaryBtn")
        self.prepare_cand_btn.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
        self.preview_seam_btn.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
        self.prepare_cand_btn.clicked.connect(lambda: self._emit_cand_or_active_action(self.prepare_candidate_requested))
        self.preview_seam_btn.clicked.connect(lambda: self._emit_cand_or_active_action(self.preview_seam_requested))
        sbtn1.addWidget(self.prepare_cand_btn)
        sbtn1.addWidget(self.preview_seam_btn, 1)
        smv.addLayout(sbtn1)

        self.safety_badge_lbl = QLabel("Safety Gate: Not Run")
        self.safety_badge_lbl.setWordWrap(True)
        self.safety_badge_lbl.setStyleSheet(
            f"background:#23272D; border:1px solid {TEXT_MUTED}; border-radius:6px; "
            f"padding:2px 6px; font-size:7.3pt; color:{TEXT_MUTED};"
        )
        smv.addWidget(self.safety_badge_lbl)

        sbtn2 = QHBoxLayout()
        sbtn2.setSpacing(3)
        self.accept_asm_btn = QPushButton("Accept")
        self.reject_asm_btn = QPushButton("Reject && Restore")
        self.accept_asm_btn.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
        self.reject_asm_btn.setStyleSheet("padding:2px 6px; font-size:7.7pt;")
        self.accept_asm_btn.clicked.connect(self._on_accept_assembly_clicked)
        self.reject_asm_btn.clicked.connect(self._on_reject_assembly_clicked)
        sbtn2.addWidget(self.accept_asm_btn)
        sbtn2.addWidget(self.reject_asm_btn)
        smv.addLayout(sbtn2)
        av.addWidget(self.seam_mode_group)

        # Live Blender Sync & Modular GLB Export
        exp_row = QHBoxLayout()
        exp_row.setSpacing(3)
        self.sync_asm_btn = QPushButton("Sync Forge3D_Assembly")
        self.export_glb_btn = QPushButton("Export GLB…")
        for b in (self.sync_asm_btn, self.export_glb_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
            exp_row.addWidget(b, 1)
        self.sync_asm_btn.clicked.connect(self.sync_assembly_blender_requested.emit)
        self.export_glb_btn.clicked.connect(self.export_modular_glb_requested.emit)
        av.addLayout(exp_row)

        self.assembly_info_lbl = QLabel("")
        self.assembly_info_lbl.setObjectName("muted")
        self.assembly_info_lbl.setWordWrap(True)
        av.addWidget(self.assembly_info_lbl)
        v.addWidget(agrp)

        # --- Section 6: Modular Controls, Articulation & Reusable Library ---
        mgrp = QGroupBox("Modular Detection, Preview && Library")
        mv = QVBoxLayout(mgrp)
        mv.setSpacing(5)

        mdet_row = QHBoxLayout()
        self.auto_detect_btn = QPushButton("Auto-Detect Components")
        self.auto_detect_btn.setObjectName("primaryBtn")
        self.lock_comp_btn = QPushButton("Lock/Unlock")
        self.auto_detect_btn.clicked.connect(self.auto_detect_components_requested.emit)
        self.lock_comp_btn.clicked.connect(self._on_toggle_lock_clicked)
        mdet_row.addWidget(self.auto_detect_btn, 1)
        mdet_row.addWidget(self.lock_comp_btn)
        mv.addLayout(mdet_row)

        exp_sl_row = QHBoxLayout()
        exp_sl_row.addWidget(QLabel("Explode:"))
        self.explode_slider = QSlider(Qt.Orientation.Horizontal)
        self.explode_slider.setRange(0, 100)
        self.explode_slider.setValue(0)
        self.explode_apply_btn = QPushButton("Apply")
        self.explode_reset_btn = QPushButton("Reset")
        self.explode_apply_btn.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
        self.explode_reset_btn.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
        self.explode_apply_btn.clicked.connect(
            lambda: self.exploded_preview_requested.emit(self.explode_slider.value() / 100.0)
        )
        self.explode_reset_btn.clicked.connect(self._on_reset_explode)
        exp_sl_row.addWidget(self.explode_slider, 1)
        exp_sl_row.addWidget(self.explode_apply_btn)
        exp_sl_row.addWidget(self.explode_reset_btn)
        mv.addLayout(exp_sl_row)

        art_sl_row = QHBoxLayout()
        art_sl_row.addWidget(QLabel("Articulate:"))
        self.articulate_slider = QSlider(Qt.Orientation.Horizontal)
        self.articulate_slider.setRange(0, 100)
        self.articulate_slider.setValue(0)
        self.articulate_apply_btn = QPushButton("Pose")
        self.articulate_apply_btn.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
        self.articulate_apply_btn.clicked.connect(
            lambda: self.articulation_preview_requested.emit(self.articulate_slider.value() / 100.0)
        )
        art_sl_row.addWidget(self.articulate_slider, 1)
        art_sl_row.addWidget(self.articulate_apply_btn)
        mv.addLayout(art_sl_row)

        mat_row = QHBoxLayout()
        mat_row.addWidget(QLabel("Material:"))
        self.mat_kind_combo = QComboBox()
        for mk in (
            "auto_pbr",
            "wood",
            "forged_iron",
            "brushed_steel",
            "brass_gold",
            "leather",
            "stone",
            "parchment",
            "glass_transparent",
            "liquid_colored",
            "gemstone_faceted",
            "emissive_flame",
        ):
            self.mat_kind_combo.addItem(mk.replace("_", " ").title(), mk)
        self.mat_assign_btn = QPushButton("Assign")
        self.mat_assign_btn.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
        self.mat_assign_btn.clicked.connect(self._on_assign_material_clicked)
        mat_row.addWidget(self.mat_kind_combo, 1)
        mat_row.addWidget(self.mat_assign_btn)
        mv.addLayout(mat_row)

        strat_row = QHBoxLayout()
        strat_row.addWidget(QLabel("Strategy:"))
        self.strategy_combo = QComboBox()
        for s_lbl, s_id in (
            ("Preserve Original", "preserve"),
            ("Extract & Repair", "extract_and_repair"),
            ("Hybrid Reconstruct", "hybrid_reconstruct"),
            ("Procedural Precision", "procedural_precision"),
            ("Independent AI (4-View)", "independent_ai"),
            ("Library Reuse", "library_reuse"),
        ):
            self.strategy_combo.addItem(s_lbl, s_id)
        self.strategy_combo.currentIndexChanged.connect(self._on_strategy_changed)
        strat_row.addWidget(self.strategy_combo, 1)
        mv.addLayout(strat_row)

        sact_row = QHBoxLayout()
        self.regen_comp_btn = QPushButton("Regenerate")
        self.rollback_comp_btn = QPushButton("Rollback")
        self.compare_ba_btn = QPushButton("Before / After")
        for b in (self.regen_comp_btn, self.rollback_comp_btn, self.compare_ba_btn):
            b.setStyleSheet("padding:2px 6px; font-size:7.6pt;")
            sact_row.addWidget(b, 1)
        self.regen_comp_btn.clicked.connect(self._on_regenerate_component_clicked)
        self.rollback_comp_btn.clicked.connect(self._on_rollback_component_clicked)
        self.compare_ba_btn.clicked.connect(self.compare_before_after_requested.emit)
        mv.addLayout(sact_row)

        self.strategy_just_lbl = QLabel("Strategy: —")
        self.strategy_just_lbl.setObjectName("muted")
        self.strategy_just_lbl.setWordWrap(True)
        mv.addWidget(self.strategy_just_lbl)

        lib_row = QHBoxLayout()
        self.save_lib_btn = QPushButton("Save to Library…")
        self.replace_lib_btn = QPushButton("Replace from Library…")
        self.save_lib_btn.clicked.connect(self._on_save_to_library)
        self.replace_lib_btn.clicked.connect(self._on_replace_from_library)
        lib_row.addWidget(self.save_lib_btn, 1)
        lib_row.addWidget(self.replace_lib_btn, 1)
        mv.addLayout(lib_row)

        cf_row = QHBoxLayout()
        cf_row.setSpacing(3)
        self.inspect_masks_btn = QPushButton("Masks…")
        self.make_unique_btn = QPushButton("Make Unique")
        self.replace_all_btn = QPushButton("Replace All")
        self.export_part_btn = QPushButton("Export Part")
        self.godot_part_btn = QPushButton("Godot PBR")
        for b in (self.inspect_masks_btn, self.make_unique_btn, self.replace_all_btn, self.export_part_btn, self.godot_part_btn):
            b.setStyleSheet("padding:2px 4px; font-size:7.3pt;")
            cf_row.addWidget(b)
        self.inspect_masks_btn.clicked.connect(lambda: self._emit_selected(self.inspect_masks_requested))
        self.make_unique_btn.clicked.connect(lambda: self._emit_selected(self.make_unique_requested))
        self.replace_all_btn.clicked.connect(lambda: self._emit_selected(self.replace_all_matching_requested))
        self.export_part_btn.clicked.connect(lambda: self._emit_selected(self.export_single_component_requested))
        self.godot_part_btn.clicked.connect(lambda: self._emit_selected(self.inspect_component_godot_requested))
        mv.addLayout(cf_row)

        self.modular_prov_lbl = QLabel("Provenance: — | Relationship: —")
        self.modular_prov_lbl.setObjectName("muted")
        self.modular_prov_lbl.setWordWrap(True)
        mv.addWidget(self.modular_prov_lbl)
        v.addWidget(mgrp)

        v.addStretch(1)
        self.scroll.setWidget(host)
        outer.addWidget(self.scroll)
        self._on_selection_mode_changed()
        self._update_mode_group_visibility("rigid_socket", is_root=True)

    @staticmethod
    def _make_spin(lo: float, hi: float, val: float, step: float, decimals: int = 3) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is None:
            self._graph = None
            self.tree.clear()
            self.cand_list.clear()
            self.version_combo.clear()
            self.integrity_pill.setText("No Asset")
            self._update_ref_tiles(None)

    def set_assembly(self, graph: AssemblyGraph | None, *, original_intact: bool = True) -> None:
        self._graph = graph
        self._updating_controls = True
        try:
            self.tree.clear()
            if graph is None:
                self.integrity_pill.setText("No Asset")
                return
            if original_intact:
                self.integrity_pill.setText("Source OK")
                self.integrity_pill.setStyleSheet(
                    f"background:#1A2D24; border:1px solid {ACCENT_EMERALD}; border-radius:9px; "
                    f"padding:2px 7px; font-size:7.2pt; color:{ACCENT_EMERALD};"
                )
            else:
                self.integrity_pill.setText("Source Modified!")
                self.integrity_pill.setStyleSheet(
                    "background:#3A1D1D; border:1px solid #E05252; border-radius:9px; "
                    "padding:2px 8px; font-size:7.6pt; color:#E05252;"
                )

            # Two-pass recursive hierarchy construction (supports ANY nesting depth!)
            item_map: dict[str, QTreeWidgetItem] = {}
            for cid, node in graph.nodes.items():
                vis_mark = " [isolated]" if node.isolated else ("" if node.visible else " [hidden]")
                geom_mark = "" if node.modeled_geometry else " [tex]"
                uniq_mark = " [unique]" if node.is_unique_override else ""
                mode_lbl = "root" if cid == graph.root_component_id else (
                    "inst" if node.shared_definition_id and not node.is_unique_override else (
                        "socket" if node.assembly_mode == "rigid_socket" else "seam"
                    )
                )
                ti = QTreeWidgetItem([f"{node.name}{vis_mark}{geom_mark}{uniq_mark}", mode_lbl, node.status])
                ti.setData(0, Qt.ItemDataRole.UserRole, cid)
                item_map[cid] = ti

            for cid, node in graph.nodes.items():
                ti = item_map[cid]
                pid = node.parent_component_id or ""
                if cid != graph.root_component_id and pid in item_map and pid != cid:
                    item_map[pid].addChild(ti)
                else:
                    self.tree.addTopLevelItem(ti)

            # Expand top 2 levels by default so nested spokes/rivets remain clean & navigable
            for i in range(self.tree.topLevelItemCount()):
                top = self.tree.topLevelItem(i)
                if top is not None:
                    top.setExpanded(True)
                    for j in range(top.childCount()):
                        ch = top.child(j)
                        if ch is not None and ch.childCount() <= 8:
                            ch.setExpanded(True)
            target_id = self._selected_component_id if self._selected_component_id in graph.nodes else graph.root_component_id
            if target_id in item_map:
                self.tree.setCurrentItem(item_map[target_id])
                self._selected_component_id = target_id
                self._refresh_selected_component_details(graph.nodes[target_id])
        finally:
            self._updating_controls = False

    def _selected_node(self) -> ComponentNode | None:
        if self._graph is None or not self._selected_component_id:
            return None
        return self._graph.nodes.get(self._selected_component_id)

    def _refresh_selected_component_details(self, node: ComponentNode | None) -> None:
        self.cand_list.clear()
        self.version_combo.clear()
        if node is None:
            self._update_ref_tiles(None)
            self._update_mode_group_visibility("rigid_socket", is_root=True)
            self.set_assembly_state_badge("original")
            self.update_safety_report(None)
            return

        prev_guard = self._updating_controls
        self._updating_controls = True
        try:
            # Sync component metadata & creation controls (fixes 4.5A UI mode mismatch bug)
            self.comp_name_edit.setText(node.name)
            self.role_tag_edit.setText(node.role_tag)
            idx_mode = self.assembly_mode_combo.findData(node.assembly_mode)
            if idx_mode >= 0:
                self.assembly_mode_combo.setCurrentIndex(idx_mode)

            # Sync cut_spec controls when present
            if node.cut_spec is not None:
                cs = node.cut_spec
                idx_sel = self.selection_mode_combo.findData(cs.selection_mode)
                if idx_sel >= 0:
                    self.selection_mode_combo.setCurrentIndex(idx_sel)
                pos = cs.box_center if cs.selection_mode == "oriented_box" else (
                    cs.seed_points[0] if (cs.selection_mode in ("geodesic_seed_radius", "connected_component") and cs.seed_points) else cs.plane_origin
                )
                if len(pos) == 3:
                    self.pos_x.setValue(float(pos[0]))
                    self.pos_y.setValue(float(pos[1]))
                    self.pos_z.setValue(float(pos[2]))
                if cs.selection_mode == "oriented_box":
                    self.rot_pitch.setValue(float(cs.box_rotation_euler_deg[0]))
                    self.rot_roll.setValue(float(cs.box_rotation_euler_deg[1]))
                    self.rot_yaw.setValue(float(cs.box_rotation_euler_deg[2]))
                    self.size_x.setValue(float(cs.box_extents[0]))
                    self.size_y.setValue(float(cs.box_extents[1]))
                    self.size_z.setValue(float(cs.box_extents[2]))
                else:
                    pitch, yaw = pitch_yaw_deg_from_normal(cs.plane_normal)
                    self.rot_pitch.setValue(float(pitch))
                    self.rot_yaw.setValue(float(yaw))
                    self.rot_roll.setValue(0.0)
                self.radius_spin.setValue(float(cs.geodesic_radius_ratio))
                self.flip_side_chk.setChecked(bool(cs.flip_side))
                self.primary_only_chk.setChecked(bool(cs.keep_primary_island_only))
                self._protected_aabbs = [dict(b) for b in cs.protected_aabbs]
                self.prot_list.clear()
                for b in self._protected_aabbs:
                    self.prot_list.addItem(str(b.get("label") or "Protected Region"))
                mode_str = str(cs.selection_mode)
                self.rot_widget.setVisible(mode_str in ("oriented_plane", "oriented_box"))
                self.rot_roll.setVisible(mode_str == "oriented_box")
                self.size_widget.setVisible(mode_str == "oriented_box")
                self.radius_widget.setVisible(mode_str == "geodesic_seed_radius")

            if hasattr(self, "modular_prov_lbl"):
                lk = " [LOCKED]" if node.locked else ""
                art_t = node.articulation.articulation_type if node.articulation else "none"
                mat_k = node.material_profile.material_kind if node.material_profile else "auto_pbr"
                self.modular_prov_lbl.setText(
                    f"Provenance: {node.identification_provenance} ({node.confidence_score:.2f}){lk} | "
                    f"Rel: {node.relationship_kind} | Art: {art_t} | Mat: {mat_k}"
                )
            if hasattr(self, "mat_kind_combo") and node.material_profile is not None:
                mk_idx = self.mat_kind_combo.findData(node.material_profile.material_kind)
                if mk_idx >= 0:
                    self.mat_kind_combo.setCurrentIndex(mk_idx)
            if hasattr(self, "strategy_combo"):
                st_idx = self.strategy_combo.findData(node.reconstruction_strategy)
                if st_idx >= 0:
                    self.strategy_combo.setCurrentIndex(st_idx)
            if hasattr(self, "strategy_just_lbl"):
                just = node.strategy_justification or f"{node.reconstruction_strategy} ({node.texture_preservation_mode})"
                self.strategy_just_lbl.setText(f"Strategy: {just}")
            if hasattr(self, "rollback_comp_btn"):
                self.rollback_comp_btn.setEnabled(bool(node.previous_mesh_rel_path))

            # Sync pivot angle
            self.pivot_spin.setValue(float(node.pivot_angle_deg))
            self.pivot_slider.setValue(int(round(node.pivot_angle_deg)))

            # Sync visual state pill & mode groups
            is_root = self._graph is not None and node.component_id == self._graph.root_component_id
            state = "original" if is_root else node.assembly_state
            self.set_assembly_state_badge(state)
            self._update_mode_group_visibility(node.assembly_mode, is_root=is_root)
            self.update_safety_report(node.last_safety_report)
        finally:
            self._updating_controls = prev_guard

        for cand in node.candidates:
            active_tag = " ★" if cand.candidate_id == node.active_candidate_id else ""
            it = QListWidgetItem(f"{cand.label}{active_tag} [{cand.vertex_count:,}v]")
            it.setData(Qt.ItemDataRole.UserRole, cand.candidate_id)
            self.cand_list.addItem(it)

        for ver in node.versions:
            self.version_combo.addItem(ver.label, ver.version_id)
        if self.version_combo.count() > 0:
            self.version_combo.setCurrentIndex(self.version_combo.count() - 1)

        self._update_ref_tiles(node)

    def _update_mode_group_visibility(self, assembly_mode: str, *, is_root: bool = False) -> None:
        self.rigid_mode_group.setVisible((not is_root) and assembly_mode == "rigid_socket")
        self.seam_mode_group.setVisible((not is_root) and assembly_mode == "seam_merge")
        for w in (self.auto_fit_btn, self.undo_fit_btn, self.reset_fit_btn, self.apply_fit_btn):
            w.setEnabled(not is_root)

    def set_assembly_state_badge(self, state: str) -> None:
        labels = {
            "original": ("Original", TEXT_MUTED, "#23272D"),
            "extracted": ("Extracted", ACCENT_TEAL, "#18282B"),
            "candidate": ("Candidate", "#5DA9E9", "#172533"),
            "fitted_preview": ("Fitted Preview", WARN_AMBER, "#2D2514"),
            "assembled": ("Assembled", ACCENT_EMERALD, "#1A2D24"),
        }
        txt, col, bg = labels.get(state, (state.replace("_", " ").title(), TEXT_MUTED, "#23272D"))
        self.assembly_state_pill.setText(txt)
        self.assembly_state_pill.setStyleSheet(
            f"background:{bg}; border:1px solid {col}; border-radius:8px; "
            f"padding:1px 7px; font-size:7.4pt; color:{col};"
        )

    def update_safety_report(self, report: AssemblySafetyReport | None) -> None:
        if report is None:
            self.safety_badge_lbl.setText("Safety Gate: Not Run")
            self.safety_badge_lbl.setToolTip("Run 'Preview Seam' to execute all mandatory checks.")
            self.safety_badge_lbl.setStyleSheet(
                f"background:#23272D; border:1px solid {TEXT_MUTED}; border-radius:6px; "
                f"padding:2px 6px; font-size:7.3pt; color:{TEXT_MUTED};"
            )
            self.accept_asm_btn.setEnabled(False)
            return
        n_pass = sum(1 for c in report.checks if c.status == "passed")
        n_warn = sum(1 for c in report.checks if c.status == "warning")
        n_fail = sum(1 for c in report.checks if c.status == "failed")
        n_unv = sum(1 for c in report.checks if c.status == "unverified")
        n_tot = len(report.checks)
        if n_fail > 0:
            col, bg, head = "#E05252", "#3A1D1D", "FAILED"
            can_accept = False
        elif n_unv > 0 or n_tot == 0:
            col, bg, head = WARN_AMBER, "#2D2514", "UNVERIFIED"
            can_accept = False
        elif n_warn > 0:
            col, bg, head = WARN_AMBER, "#2D2514", "PASSED WITH WARNINGS"
            can_accept = True
        else:
            col, bg, head = ACCENT_EMERALD, "#1A2D24", "PASSED"
            can_accept = True

        self.safety_badge_lbl.setText(
            f"Safety Gate: {head} ({n_tot}: {n_pass} pass · {n_warn} warn · {n_fail} fail · {n_unv} unv)"
        )
        non_pass = [
            f"[{c.status.upper()}] {c.name}: {c.value} (thresh: {c.threshold}) — {c.detail}"
            for c in report.checks
            if c.status != "passed"
        ]
        self.safety_badge_lbl.setToolTip(
            "\n".join(non_pass) if non_pass else "All mandatory safety checks passed cleanly."
        )
        self.safety_badge_lbl.setStyleSheet(
            f"background:{bg}; border:1px solid {col}; border-radius:6px; "
            f"padding:2px 6px; font-size:7.3pt; color:{col};"
        )
        self.accept_asm_btn.setEnabled(can_accept)

    def set_clearance_info(self, text: str) -> None:
        self.clearance_lbl.setText(text)

    def set_assembly_info(self, text: str) -> None:
        self.assembly_info_lbl.setText(text)

    def build_fit_spec(self) -> FitTransformSpec:
        return FitTransformSpec(
            offset_blender=[
                float(self.fit_off_x.value()),
                float(self.fit_off_y.value()),
                float(self.fit_off_z.value()),
            ],
            rotation_euler_deg=[
                float(self.fit_rot_x.value()),
                float(self.fit_rot_y.value()),
                float(self.fit_rot_z.value()),
            ],
            uniform_scale=float(self.fit_scale_spin.value()),
            align_normal=self.fit_align_normal_chk.isChecked(),
            match_interface_diameter=self.fit_match_diam_chk.isChecked(),
        )

    def _update_ref_tiles(self, node: ComponentNode | None) -> None:
        if node is None or self._project is None:
            self.ref_prov_pill.setText("None")
            for tile in self._ref_tiles.values():
                tile.set_data()
            return
        effective, summary = resolve_effective_component_references(node)
        self.ref_prov_pill.setText(summary)
        if "Dedicated High-Res" in summary:
            col = ACCENT_EMERALD
        elif "Auto-Crop" in summary:
            col = WARN_AMBER
        elif "Mixed" in summary:
            col = ACCENT_TEAL
        else:
            col = TEXT_MUTED
        self.ref_prov_pill.setStyleSheet(
            f"background:#23272D; border:1px solid {col}; border-radius:8px; "
            f"padding:1px 7px; font-size:7.5pt; color:{col};"
        )
        for slot, tile in self._ref_tiles.items():
            item = effective.get(slot)
            if item is not None:
                p = Path(item.image_rel_path)
                full = p if p.is_absolute() else (self._project.root_dir / p)
                tile.set_data(str(full), item.native_width, item.native_height, item.provenance)
            else:
                tile.set_data()

    def _on_tree_selection_changed(self) -> None:
        if self._updating_controls:
            return
        items = self.tree.selectedItems()
        if not items:
            return
        cid = str(items[0].data(0, Qt.ItemDataRole.UserRole) or "")
        if not cid:
            return
        self._selected_component_id = cid
        node = self._selected_node()
        self._refresh_selected_component_details(node)
        self.component_selected.emit(cid)

    def _on_selection_mode_changed(self) -> None:
        mode = str(self.selection_mode_combo.currentData() or "oriented_plane")
        self.rot_widget.setVisible(mode in ("oriented_plane", "oriented_box"))
        self.rot_roll.setVisible(mode == "oriented_box")
        self.size_widget.setVisible(mode == "oriented_box")
        self.radius_widget.setVisible(mode == "geodesic_seed_radius")
        self._emit_cut_spec()

    def build_cut_spec(self) -> RegionCutSpec:
        mode = str(self.selection_mode_combo.currentData() or "oriented_plane")
        pos = [float(self.pos_x.value()), float(self.pos_y.value()), float(self.pos_z.value())]
        normal = normal_from_pitch_yaw_deg(float(self.rot_pitch.value()), float(self.rot_yaw.value()))
        return RegionCutSpec(
            selection_mode=mode,  # type: ignore[arg-type]
            plane_origin=pos,
            plane_normal=normal,
            plane_preview_size=max(0.4, float(self.size_x.value()) * 1.6),
            box_center=pos,
            box_extents=[float(self.size_x.value()), float(self.size_y.value()), float(self.size_z.value())],
            box_rotation_euler_deg=[float(self.rot_pitch.value()), float(self.rot_roll.value()), float(self.rot_yaw.value())],
            seed_points=[pos] if mode in ("geodesic_seed_radius", "connected_component") else [],
            geodesic_radius_ratio=float(self.radius_spin.value()),
            flip_side=self.flip_side_chk.isChecked(),
            keep_primary_island_only=self.primary_only_chk.isChecked(),
            protected_aabbs=list(self._protected_aabbs),
        )

    def set_picked_point_blender(self, pt_blender: list[float]) -> None:
        if len(pt_blender) != 3:
            return
        self._updating_controls = True
        try:
            self.pos_x.setValue(float(pt_blender[0]))
            self.pos_y.setValue(float(pt_blender[1]))
            self.pos_z.setValue(float(pt_blender[2]))
        finally:
            self._updating_controls = False
        self.pick_btn.setChecked(False)
        self.selection_status_lbl.setText(
            f"Picked point: ({pt_blender[0]:.3f}, {pt_blender[1]:.3f}, {pt_blender[2]:.3f}) [Blender Z-up]"
        )
        self._emit_cut_spec()

    def _emit_cut_spec(self) -> None:
        if self._updating_controls:
            return
        self.cut_spec_changed.emit(self.build_cut_spec())

    def _add_protect_below_plane(self) -> None:
        z_cut = float(self.pos_z.value()) - 0.04
        box = {"label": f"Protect z <= {z_cut:.2f}", "min": [-2.5, -2.5, -3.0], "max": [2.5, 2.5, round(z_cut, 4)]}
        self._protected_aabbs.append(box)
        self.prot_list.addItem(box["label"])
        self._emit_cut_spec()

    def _clear_protected(self) -> None:
        self._protected_aabbs.clear()
        self.prot_list.clear()
        self._emit_cut_spec()

    def set_selection_status(self, text: str) -> None:
        self.selection_status_lbl.setText(text)

    def set_candidate_info(self, text: str) -> None:
        self.cand_info_lbl.setText(text)

    def set_generation_running(self, running: bool, message: str = "") -> None:
        self.gen_btn.setEnabled(not running)
        self.cancel_gen_btn.setEnabled(running)
        self.gen_progress.setVisible(running)
        if running:
            self.gen_progress.setRange(0, 0)
            if message:
                self.cand_info_lbl.setText(message)
        else:
            self.gen_progress.setRange(0, 100)
            self.gen_progress.setValue(100)

    def update_generation_progress(self, message: str, step: int, total: int, indeterminate: bool) -> None:
        self.gen_progress.setVisible(True)
        if indeterminate or total <= 0:
            self.gen_progress.setRange(0, 0)
        else:
            self.gen_progress.setRange(0, total)
            self.gen_progress.setValue(min(step, total))
        if message:
            self.cand_info_lbl.setText(message)

    def _on_isolate_clicked(self) -> None:
        if self._selected_component_id:
            self.isolate_requested.emit(self._selected_component_id)

    def _on_toggle_vis_clicked(self) -> None:
        if self._selected_component_id:
            self.toggle_visible_requested.emit(self._selected_component_id)

    def _on_save_version(self) -> None:
        node = self._selected_node()
        if node is None:
            return
        label, ok = QInputDialog.getText(self, "Save Component Version", "Version label:", text=f"v{len(node.versions) + 1}")
        if ok and label.strip():
            self.save_version_requested.emit(node.component_id, label.strip())

    def _on_reopen_version(self) -> None:
        node = self._selected_node()
        if node is None or self.version_combo.count() == 0:
            return
        ver_id = str(self.version_combo.currentData() or "")
        if ver_id:
            self.reopen_version_requested.emit(node.component_id, ver_id)

    def _on_extract_clicked(self) -> None:
        name = self.comp_name_edit.text().strip() or "Component"
        role = self.role_tag_edit.text().strip() or name.lower().replace(" ", "_")
        mode = str(self.assembly_mode_combo.currentData() or "rigid_socket")
        self.extract_component_requested.emit(name, role, mode, self.build_cut_spec())

    def _on_add_dedicated_refs(self) -> None:
        if self._selected_component_id:
            self.add_dedicated_refs_requested.emit(self._selected_component_id)

    def _on_auto_crop_refs(self) -> None:
        if self._selected_component_id:
            self.auto_crop_refs_requested.emit(self._selected_component_id)

    def _on_ref_tile_clicked(self, slot: str) -> None:
        if self._selected_component_id:
            self.replace_ref_slot_requested.emit(self._selected_component_id, slot)

    def _on_clear_refs(self) -> None:
        if self._selected_component_id:
            self.clear_refs_requested.emit(self._selected_component_id)

    def _on_preset_changed(self) -> None:
        preset = str(self.preset_combo.currentData() or "high")
        if preset == "draft":
            self.res_combo.setCurrentIndex(0)
            self.steps_spin.setValue(20)
        elif preset == "balanced":
            self.res_combo.setCurrentIndex(0)
            self.steps_spin.setValue(30)
        elif preset == "high":
            self.res_combo.setCurrentIndex(1)
            self.steps_spin.setValue(45)

    def _on_generate_clicked(self) -> None:
        if not self._selected_component_id:
            return
        params = {
            "octree_resolution": int(self.res_combo.currentData() or 380),
            "num_inference_steps": int(self.steps_spin.value()),
            "seed": int(self.seed_spin.value()),
            "candidate_count": int(self.cand_count_spin.value()),
        }
        self.generate_candidates_requested.emit(self._selected_component_id, params)

    def _on_import_external(self) -> None:
        if self._selected_component_id:
            self.import_external_candidate_requested.emit(self._selected_component_id)

    def _emit_cand_action(self, sig) -> None:
        item = self.cand_list.currentItem()
        if not self._selected_component_id or item is None:
            return
        cand_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if cand_id:
            sig.emit(self._selected_component_id, cand_id)

    def _emit_cand_or_active_action(self, sig) -> None:
        if not self._selected_component_id:
            return
        item = self.cand_list.currentItem()
        cand_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item is not None else ""
        if not cand_id:
            node = self._selected_node()
            if node is not None:
                cand_id = node.active_candidate_id or ""
        if cand_id:
            sig.emit(self._selected_component_id, cand_id)

    def _on_apply_fit_override(self) -> None:
        if not self._selected_component_id:
            return
        item = self.cand_list.currentItem()
        cand_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item is not None else ""
        if not cand_id:
            node = self._selected_node()
            if node is not None:
                cand_id = node.active_candidate_id or ""
        if cand_id:
            self.fit_override_changed.emit(self._selected_component_id, cand_id, self.build_fit_spec())

    def _on_undo_fit_clicked(self) -> None:
        if self._selected_component_id:
            self.undo_fit_requested.emit(self._selected_component_id)

    def _on_reset_fit_clicked(self) -> None:
        if self._selected_component_id:
            self.reset_fit_requested.emit(self._selected_component_id)

    def _on_detach_socket_clicked(self) -> None:
        if self._selected_component_id:
            self.detach_socket_requested.emit(self._selected_component_id)

    def _on_pivot_slider_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            self.pivot_spin.setValue(float(value))
        finally:
            self._updating_controls = False
        if self._selected_component_id:
            self.pivot_angle_changed.emit(self._selected_component_id, float(value))

    def _on_pivot_spin_changed(self, value: float) -> None:
        if self._updating_controls:
            return
        self._updating_controls = True
        try:
            self.pivot_slider.setValue(int(round(value)))
        finally:
            self._updating_controls = False
        if self._selected_component_id:
            self.pivot_angle_changed.emit(self._selected_component_id, float(value))

    def _on_accept_assembly_clicked(self) -> None:
        if self._selected_component_id:
            self.accept_assembly_requested.emit(self._selected_component_id)

    def _on_reject_assembly_clicked(self) -> None:
        if self._selected_component_id:
            self.reject_assembly_requested.emit(self._selected_component_id)

    def _on_toggle_lock_clicked(self) -> None:
        if self._selected_component_id:
            self.toggle_lock_requested.emit(self._selected_component_id)

    def _on_reset_explode(self) -> None:
        self.explode_slider.setValue(0)
        self.articulate_slider.setValue(0)
        self.exploded_preview_requested.emit(0.0)

    def _on_assign_material_clicked(self) -> None:
        if self._selected_component_id:
            mk = str(self.mat_kind_combo.currentData() or "auto_pbr")
            self.assign_material_profile_requested.emit(self._selected_component_id, mk)

    def _emit_selected(self, sig) -> None:
        if self._selected_component_id:
            sig.emit(self._selected_component_id)

    def _on_save_to_library(self) -> None:
        if self._selected_component_id:
            self.save_component_library_requested.emit(self._selected_component_id)

    def _on_replace_from_library(self) -> None:
        if self._selected_component_id:
            self.replace_from_library_requested.emit(self._selected_component_id)

    def _on_strategy_changed(self) -> None:
        if self._updating_controls or not self._selected_component_id:
            return
        st = str(self.strategy_combo.currentData() or "extract_and_repair")
        self.assign_strategy_requested.emit(self._selected_component_id, st)

    def _on_regenerate_component_clicked(self) -> None:
        if not self._selected_component_id:
            return
        st = str(self.strategy_combo.currentData() or "extract_and_repair")
        self.regenerate_component_requested.emit(self._selected_component_id, st)

    def _on_rollback_component_clicked(self) -> None:
        if self._selected_component_id:
            self.rollback_component_requested.emit(self._selected_component_id)
