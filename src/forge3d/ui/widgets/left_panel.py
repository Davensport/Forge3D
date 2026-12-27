"""Left Workspace Panel: Responsive 9-slot Reference Manager, Project Assets, and Settings."""

from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QGuiApplication, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from forge3d.core.models import (
    AssetCategory,
    PROCESSING_MODE_BUDGETS,
    ProcessingMode,
    ReferenceImageItem,
    ReferenceSlotType,
)
from forge3d.project.manager import ProjectManager
from forge3d.references.functional_refs import (
    analyze_reference_coverage,
    import_functional_reference,
    remove_functional_reference,
)
from forge3d.references.processor import (
    check_reference_consistency,
    import_reference_file,
    remove_reference,
)
from forge3d.references.slots import (
    ANATOMICAL_CONVENTION_HELP,
    REFERENCE_SLOTS,
    ReferenceSlotSpec,
)
from forge3d.ui.theme import WARN_AMBER
from forge3d.ui.widgets.reference_editor import ReferenceEditorDialog


class ReferenceSlotCard(QFrame):
    """Compact responsive drag-and-drop card for one canonical reference slot."""

    file_dropped = Signal(object, str)  # slot, path
    browse_clicked = Signal(object)     # slot
    paste_clicked = Signal(object)      # slot
    edit_clicked = Signal(str)          # ref_id
    remove_clicked = Signal(str)        # ref_id

    def __init__(self, spec: ReferenceSlotSpec, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._item: ReferenceImageItem | None = None
        self.setObjectName("card")
        self.setAcceptDrops(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)
        self.setToolTip(f"{spec.label}\n{spec.description}")

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 5, 6, 5)
        root.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(spec.short_label)
        lbl.setStyleSheet("font-weight: 600; font-size: 8.2pt;")
        header.addWidget(lbl)
        header.addStretch(1)
        self.count_lbl = QLabel("")
        self.count_lbl.setObjectName("muted")
        header.addWidget(self.count_lbl)
        root.addLayout(header)

        self.thumb = QLabel("Drop / Load")
        self.thumb.setFixedHeight(60)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.thumb.setMinimumWidth(0)
        self.thumb.setStyleSheet(
            "background-color: #141618; border: 1px dashed #343C47; border-radius: 3px; "
            "color: #7D8793; font-size: 7.5pt;"
        )
        root.addWidget(self.thumb)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(2)

        self.browse_btn = QPushButton("Load")
        self.paste_btn = QPushButton("Paste")
        self.edit_btn = QPushButton("Edit")
        self.del_btn = QPushButton("×")
        self.browse_btn.setToolTip("Browse image file")
        self.paste_btn.setToolTip("Paste image from clipboard")
        self.edit_btn.setToolTip("Crop, rotate, mirror, remove background & normalize")
        self.del_btn.setToolTip("Remove reference from slot")

        for b in (self.browse_btn, self.paste_btn, self.edit_btn, self.del_btn):
            b.setObjectName("cardBtn")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored if b is not self.del_btn else QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.del_btn.setFixedWidth(20)

        self.browse_btn.clicked.connect(lambda: self.browse_clicked.emit(self.spec.slot))
        self.paste_btn.clicked.connect(lambda: self.paste_clicked.emit(self.spec.slot))
        self.edit_btn.clicked.connect(self._on_edit)
        self.del_btn.clicked.connect(self._on_del)

        btn_row.addWidget(self.browse_btn, 1)
        btn_row.addWidget(self.paste_btn, 1)
        btn_row.addWidget(self.edit_btn, 1)
        btn_row.addWidget(self.del_btn, 0)
        root.addLayout(btn_row)

        self.edit_btn.setEnabled(False)
        self.del_btn.setEnabled(False)

    def _on_edit(self) -> None:
        if self._item:
            self.edit_clicked.emit(self._item.id)

    def _on_del(self) -> None:
        if self._item:
            self.remove_clicked.emit(self._item.id)

    def update_display(self, project_root: Path | None, items: list[ReferenceImageItem]) -> None:
        if not items or project_root is None:
            self._item = None
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("Drop / Load")
            self.count_lbl.setText("")
            self.edit_btn.setEnabled(False)
            self.del_btn.setEnabled(False)
            return

        self._item = items[-1]
        proc = project_root / self._item.processed_rel_path
        pm = QPixmap(str(proc))
        if not pm.isNull():
            self.thumb.setText("")
            tw = max(72, self.thumb.width() - 6)
            self.thumb.setPixmap(
                pm.scaled(tw, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        else:
            self.thumb.setText(self._item.source_filename[:14])
        self.count_lbl.setText(f"×{len(items)}" if len(items) > 1 else f"w:{self._item.weight:.1f}")
        self.edit_btn.setEnabled(True)
        self.del_btn.setEnabled(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        local = urls[0].toLocalFile()
        if local and Path(local).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            self.file_dropped.emit(self.spec.slot, local)


class _ResponsiveRefScrollArea(QScrollArea):
    """ScrollArea that switches the reference grid between 1 and 2 columns cleanly with zero H-scroll."""

    def __init__(self, cards: list[ReferenceSlotCard], parent=None) -> None:
        super().__init__(parent)
        self._cards = cards
        self._cols = 0

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.viewport().setObjectName("scrollViewport")

        self._host = QWidget()
        self._host.setObjectName("scrollHost")
        self._grid = QGridLayout(self._host)
        self._grid.setContentsMargins(0, 0, 4, 4)
        self._grid.setSpacing(6)
        self.setWidget(self._host)

        self._relayout(2)

    def _relayout(self, cols: int) -> None:
        if cols == self._cols:
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for c in range(2):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)
        for idx, card in enumerate(self._cards):
            self._grid.addWidget(card, idx // cols, idx % cols)
        self._grid.setRowStretch((len(self._cards) + cols - 1) // cols, 1)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        vw = self.viewport().width()
        target_cols = 2 if vw >= 272 else 1
        self._relayout(target_cols)


class LeftPanel(QFrame):
    """Left dock housing References, Project Assets, and Asset/Generation Settings."""

    references_changed = Signal()
    asset_activated = Signal(str)  # path to mesh/blend
    asset_category_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.setMinimumWidth(220)
        self._project: ProjectManager | None = None
        self._slot_cards: dict[ReferenceSlotType, ReferenceSlotCard] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        tabs = QTabWidget()
        tabs.addTab(self._build_references_tab(), "References")
        tabs.addTab(self._build_assets_tab(), "Assets")
        tabs.addTab(self._build_settings_tab(), "Settings")
        layout.addWidget(tabs)

    def _build_references_tab(self) -> QWidget:
        wrapper = QWidget()
        wrapper.setObjectName("tabPage")
        v = QVBoxLayout(wrapper)
        v.setContentsMargins(6, 6, 4, 4)
        v.setSpacing(6)

        conv = QLabel("Left / Right = Subject's anatomical sides")
        conv.setToolTip(ANATOMICAL_CONVENTION_HELP)
        conv.setWordWrap(True)
        conv.setStyleSheet("color: #35B3A4; font-size: 8pt; font-weight: 600;")
        v.addWidget(conv)

        self.warnings_lbl = QLabel("")
        self.warnings_lbl.setWordWrap(True)
        self.warnings_lbl.setVisible(False)
        self.warnings_lbl.setStyleSheet(
            f"background-color: #2B2416; border: 1px solid {WARN_AMBER}; border-radius: 3px; "
            f"padding: 4px 6px; font-size: 7.8pt; color: #F0C674;"
        )
        v.addWidget(self.warnings_lbl)

        cards: list[ReferenceSlotCard] = []
        for spec in REFERENCE_SLOTS:
            card = ReferenceSlotCard(spec)
            card.file_dropped.connect(self._on_add_file)
            card.browse_clicked.connect(self._on_browse)
            card.paste_clicked.connect(self._on_paste)
            card.edit_clicked.connect(self._on_edit)
            card.remove_clicked.connect(self._on_remove)
            self._slot_cards[spec.slot] = card
            cards.append(card)

        self.ref_scroll = _ResponsiveRefScrollArea(cards)
        v.addWidget(self.ref_scroll, 1)

        # Compact collapsible optional Regional & Functional State Refs drawer
        self.func_toggle_btn = QPushButton("▸ Regional & State Refs (Optional)")
        self.func_toggle_btn.setCheckable(True)
        self.func_toggle_btn.setChecked(False)
        self.func_toggle_btn.setStyleSheet("text-align: left; font-weight: 600; font-size: 8pt;")
        self.func_toggle_btn.toggled.connect(self._on_toggle_func_drawer)
        v.addWidget(self.func_toggle_btn)

        self.func_drawer = QFrame()
        self.func_drawer.setObjectName("card")
        self.func_drawer.setVisible(False)
        fd = QVBoxLayout(self.func_drawer)
        fd.setContentsMargins(6, 5, 6, 5)
        fd.setSpacing(4)

        fd_note = QLabel("Optional close-ups & articulated states (kept separate from static multi-view gen).")
        fd_note.setObjectName("muted")
        fd_note.setWordWrap(True)
        fd.addWidget(fd_note)

        row_sel = QHBoxLayout()
        self.func_region_combo = QComboBox()
        for r_lbl in ("head", "eyes", "mouth", "hands", "feet", "armor", "mechanism", "interior"):
            self.func_region_combo.addItem(r_lbl, r_lbl)
        self.func_state_combo = QComboBox()
        for st_lbl in (
            "eye_closeup",
            "eyes_closed",
            "mouth_open",
            "mouth_interior",
            "teeth_tongue",
            "hand_palm",
            "hand_back",
            "foot_detail",
            "armor_accessory",
            "mechanical_open",
            "mechanical_closed",
            "internal_cutaway",
        ):
            self.func_state_combo.addItem(st_lbl, st_lbl)
        row_sel.addWidget(self.func_region_combo, 1)
        row_sel.addWidget(self.func_state_combo, 1)
        fd.addLayout(row_sel)

        row_btn = QHBoxLayout()
        b_add_f = QPushButton("Load Ref…")
        b_rm_f = QPushButton("Remove")
        b_add_f.setObjectName("cardBtn")
        b_rm_f.setObjectName("cardBtn")
        b_add_f.clicked.connect(self._on_add_functional_ref)
        b_rm_f.clicked.connect(self._on_remove_functional_ref)
        row_btn.addWidget(b_add_f)
        row_btn.addWidget(b_rm_f)
        fd.addLayout(row_btn)

        self.func_cov_lbl = QLabel("Coverage: —")
        self.func_cov_lbl.setObjectName("secondary")
        self.func_cov_lbl.setWordWrap(True)
        fd.addWidget(self.func_cov_lbl)

        self.func_list = QListWidget()
        self.func_list.setMaximumHeight(92)
        fd.addWidget(self.func_list)
        v.addWidget(self.func_drawer)
        return wrapper

    def _build_assets_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        lbl = QLabel("Double-click an asset to load it in the viewport:")
        lbl.setObjectName("muted")
        lbl.setWordWrap(True)
        v.addWidget(lbl)

        self.assets_list = QListWidget()
        self.assets_list.itemDoubleClicked.connect(self._on_asset_double_click)
        v.addWidget(self.assets_list, 1)

        refresh_btn = QPushButton("Refresh Project Assets")
        refresh_btn.clicked.connect(self.refresh_assets)
        v.addWidget(refresh_btn)
        return w

    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        w.setObjectName("tabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        lbl_cat = QLabel("ASSET PIPELINE TYPE")
        lbl_cat.setObjectName("sectionTitle")
        v.addWidget(lbl_cat)

        self.category_combo = QComboBox()
        for cat in AssetCategory:
            self.category_combo.addItem(cat.value.title(), cat)
        self.category_combo.currentIndexChanged.connect(self._on_category_changed)
        v.addWidget(self.category_combo)

        lbl_mode = QLabel("PROCESSING BUDGET")
        lbl_mode.setObjectName("sectionTitle")
        v.addWidget(lbl_mode)

        self.mode_combo = QComboBox()
        for mode in ProcessingMode:
            desc, _mins = PROCESSING_MODE_BUDGETS[mode]
            self.mode_combo.addItem(f"{mode.value.title()} ({desc})", mode)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        v.addWidget(self.mode_combo)

        banner = QLabel(
            "Local AI geometry generation (Hunyuan3D-2mv) is available in the Right Panel → 'AI Generate' tab. "
            "Texturing (Phase 5) and Autonomous Refinement (Phases 3–4) remain upcoming."
        )
        banner.setObjectName("bannerUpcoming")
        banner.setWordWrap(True)
        v.addWidget(banner)

        tex_btn = QPushButton("Generate Textures (Phase 5)")
        tex_btn.setEnabled(False)
        v.addWidget(tex_btn)

        v.addStretch(1)
        return w

    # --- Project Binding ---
    def set_project(self, project: ProjectManager | None) -> None:
        self._project = project
        if project is not None:
            idx = self.category_combo.findData(project.metadata.asset_category)
            if idx >= 0:
                self.category_combo.blockSignals(True)
                self.category_combo.setCurrentIndex(idx)
                self.category_combo.blockSignals(False)
            midx = self.mode_combo.findData(project.metadata.processing_mode)
            if midx >= 0:
                self.mode_combo.blockSignals(True)
                self.mode_combo.setCurrentIndex(midx)
                self.mode_combo.blockSignals(False)
        self.refresh_references()
        self.refresh_assets()

    def refresh_references(self) -> None:
        if self._project is None:
            for card in self._slot_cards.values():
                card.update_display(None, [])
            self.warnings_lbl.setVisible(False)
            return

        refs = self._project.metadata.references
        for slot, card in self._slot_cards.items():
            matched = [r for r in refs if r.slot == slot]
            card.update_display(self._project.root_dir, matched)

        warnings = check_reference_consistency(refs)
        if warnings:
            self.warnings_lbl.setText("\n".join(f"• {w.message}" for w in warnings))
            self.warnings_lbl.setVisible(True)
        else:
            self.warnings_lbl.setVisible(False)
        self.refresh_functional_references()

    def _on_toggle_func_drawer(self, checked: bool) -> None:
        self.func_drawer.setVisible(checked)
        self.func_toggle_btn.setText(
            ("▾ " if checked else "▸ ") + "Regional & State Refs (Optional)"
        )

    def refresh_functional_references(self) -> None:
        self.func_list.clear()
        if self._project is None:
            self.func_cov_lbl.setText("Coverage: open a project")
            return
        frefs = self._project.metadata.functional_references
        cov = analyze_reference_coverage(
            self._project.metadata.asset_category,
            self._project.metadata.references,
            frefs,
        )
        self.func_cov_lbl.setText(
            f"Added: {len(frefs)} | Optional inferred fallbacks: {len(cov.inferred_fallbacks)}"
        )
        for item in frefs:
            li = QListWidgetItem(f"{item.region_tag}:{item.state_tag} [{item.source_kind}] {item.source_filename}")
            li.setData(Qt.ItemDataRole.UserRole, item.id)
            self.func_list.addItem(li)

    def _on_add_functional_ref(self) -> None:
        if self._project is None:
            QMessageBox.information(self, "No Project", "Create or open a project first.")
            return
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Regional / State Reference", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not p:
            return
        reg = str(self.func_region_combo.currentData() or "head")
        st = str(self.func_state_combo.currentData() or "eye_closeup")
        import_functional_reference(self._project, p, region_tag=reg, state_tag=st)  # type: ignore[arg-type]
        self.refresh_functional_references()
        self.references_changed.emit()

    def _on_remove_functional_ref(self) -> None:
        if self._project is None:
            return
        cur = self.func_list.currentItem()
        if cur is None:
            return
        rid = str(cur.data(Qt.ItemDataRole.UserRole) or "")
        if rid and remove_functional_reference(self._project, rid):
            self.refresh_functional_references()
            self.references_changed.emit()

    def refresh_assets(self) -> None:
        self.assets_list.clear()
        if self._project is None:
            return
        for p in self._project.list_asset_files():
            rel = str(p.relative_to(self._project.root_dir))
            item = QListWidgetItem(rel)
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            item.setToolTip(str(p))
            self.assets_list.addItem(item)

    # --- Handlers ---
    def _ensure_project(self) -> bool:
        if self._project is None:
            QMessageBox.information(self, "No Project Open", "Create or open a Forge3D project first.")
            return False
        return True

    def _on_add_file(self, slot: ReferenceSlotType, path_str: str) -> None:
        if not self._ensure_project() or self._project is None:
            return
        try:
            import_reference_file(self._project, slot, Path(path_str))
            self.refresh_references()
            self.references_changed.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Reference Import Error", str(exc))

    def _on_browse(self, slot: ReferenceSlotType) -> None:
        if not self._ensure_project():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select Reference Image ({slot.value.title()})",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if path:
            self._on_add_file(slot, path)

    def _on_paste(self, slot: ReferenceSlotType) -> None:
        if not self._ensure_project():
            return
        img = QGuiApplication.clipboard().image()
        if img.isNull():
            QMessageBox.information(self, "Clipboard Empty", "No image found in the clipboard.")
            return
        tmp = Path(tempfile.gettempdir()) / f"forge3d_paste_{slot.value}.png"
        img.save(str(tmp), "PNG")
        self._on_add_file(slot, str(tmp))

    def _on_edit(self, ref_id: str) -> None:
        if self._project is None:
            return
        target = next((r for r in self._project.metadata.references if r.id == ref_id), None)
        if target is None:
            return
        dlg = ReferenceEditorDialog(self._project, target, self)
        if dlg.exec():
            self.refresh_references()
            self.references_changed.emit()

    def _on_remove(self, ref_id: str) -> None:
        if self._project is None:
            return
        remove_reference(self._project, ref_id, delete_files=False)
        self.refresh_references()
        self.references_changed.emit()

    def _on_asset_double_click(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self.asset_activated.emit(str(path))

    def _on_category_changed(self) -> None:
        if self._project is None:
            return
        cat = self.category_combo.currentData()
        if isinstance(cat, AssetCategory):
            self._project.metadata.asset_category = cat
            self._project.save()
            self.asset_category_changed.emit(cat.value)

    def _on_mode_changed(self) -> None:
        if self._project is None:
            return
        mode = self.mode_combo.currentData()
        if isinstance(mode, ProcessingMode):
            self._project.metadata.processing_mode = mode
            self._project.metadata.max_budget_minutes = PROCESSING_MODE_BUDGETS[mode][1]
            self._project.save()
