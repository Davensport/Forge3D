"""Tier 1 rapid unit & offscreen UI tests for Milestone 4D (target < 30s)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from forge3d.config.settings import AppSettings
from forge3d.inspection.comparison import detect_paired_contour_shift
from forge3d.inspection.schemas import (
    DiscrepancyRegion,
    FindingSourceType,
    InspectionFinding,
)
from forge3d.project.manager import ProjectManager
from forge3d.refinement.blender_sync import RefinedBlenderSyncManager
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.engine import _propose_repair_for_cluster
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    EvidenceTier,
    LocalizationAccuracyClass,
    ProtectedRegionSpec,
    RepairOutcome,
)
from forge3d.refinement.session import (
    InteractiveRefinementSession,
    ProposalViewItem,
    RepairPreviewResult,
)
from forge3d.refinement.worker_pool import ManagedRenderWorker
from forge3d.tools.registry import build_default_tool_registry
from forge3d.ui.main_window import MainWindow


def _make_sample_glb(path: Path, radius: float = 0.4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    m.export(str(path))
    return path


def test_paired_contour_shift_detects_drake_style_tail_bend() -> None:
    """Paired dorsal Red (missing) + ventral Blue (excess) must classify as contour_deviation, never trim."""
    h, w = 256, 256
    ref = np.zeros((h, w), dtype=bool)
    ren = np.zeros((h, w), dtype=bool)
    # Reference tail sweeps higher; generated tail droops slightly lower
    ref[145:175, 110:230] = True
    ren[160:190, 110:230] = True

    info = detect_paired_contour_shift(ref, ren, [110 / w, 160 / h, 230 / w, 190 / h], primary_kind="excess")
    assert info["is_paired_shift"] is True
    assert info["paired_opposite_ratio"] >= 0.85
    assert info["shift_direction_2d"][1] < -0.5  # missing is ABOVE (negative Y) excess

    # Pure one-sided excess (no paired missing edge) must NOT be classified as a shift
    ref2 = np.zeros((h, w), dtype=bool)
    ren2 = np.zeros((h, w), dtype=bool)
    ref2[145:175, 110:230] = True
    ren2[145:195, 110:230] = True
    info2 = detect_paired_contour_shift(ref2, ren2, [110 / w, 175 / h, 230 / w, 195 / h], primary_kind="excess")
    assert info2["is_paired_shift"] is False


def test_contour_deviation_never_proposes_boolean_carve(tmp_path: Path) -> None:
    glb = _make_sample_glb(tmp_path / "drake_stub.glb")
    finding = InspectionFinding(
        category="contour_deviation",
        region_label="Left View (lower anatomical left)",
        description="Paired contour shift / curvature offset on tail",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="paired_contour_shift_cv",
        supporting_evidence=["area_ratio=0.045", "paired_contour_shift=true", "alignment_conf=0.90", "side=lower_left"],
        view_name="left",
        bbox_2d_norm=[0.45, 0.70, 0.95, 0.92],
    )
    clusters = consolidate_findings_to_clusters([finding])
    assert len(clusters) == 1
    assert clusters[0].defect_class == "contour_deviation"
    from forge3d.inspection.geometry import inspect_mesh_geometry

    geo = inspect_mesh_geometry(glb)
    prop = _propose_repair_for_cluster(clusters[0], glb, None, None, [], geo)
    assert prop is not None
    assert prop.operation_name == "deform_localized_region"
    assert prop.operation_name != "boolean_carve_region"
    assert prop.params.get("paired_contour_shift") is True


def test_approval_modes_and_ai_only_blocks_and_stale_guard(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "Projects", "ApprovalTest")
    try:
        mesh = _make_sample_glb(proj.source_meshes_dir / "asset.glb")
        sess = InteractiveRefinementSession(blender_executable="", approval_mode=ApprovalMode.SUGGEST_ONLY)
        sess.initialize_for_mesh(proj, mesh)

        # Tier 3 AI-only proposal can NEVER be previewed even with explicit_human_approval=True
        sess.proposals = [
            ProposalViewItem(
                proposal_id="ai_1",
                cluster_key="ai:front:",
                cluster_id="cls_ai",
                title="AI Note",
                description="Uncorroborated VLM claim",
                defect_class="missing_feature",
                region_label="Front",
                is_ai_only=True,
                evidence_tier=EvidenceTier.TIER_3_AI_OBSERVATION.value,
                evidence_quality="ai_semantic_only",
                localization_class=LocalizationAccuracyClass.COARSE_BBOX_ONLY.value,
                base_mesh_sha256=sess.active_mesh_sha256,
            )
        ]
        prev = sess.generate_preview("ai_1", explicit_human_approval=True)
        assert prev.can_accept is False
        assert "ai_only_never_authorized" in prev.rejection_reasons

        # Real-world CONTROLLED_VALIDATION_T2 is hard-blocked outside isolated fixtures
        with pytest.raises(PermissionError):
            sess.set_approval_mode(ApprovalMode.CONTROLLED_VALIDATION_T2)

        # Accept -> safety gate failure CANNOT be bypassed
        sess.active_preview = RepairPreviewResult(
            proposal_id="p_bad",
            cluster_id="c1",
            defect_class="degenerate_triangles",
            operation_name="clean_degenerate_geometry",
            risk_tier="T0",
            base_mesh_path=str(mesh),
            base_mesh_sha256=sess.active_mesh_sha256,
            preview_glb_path=str(mesh),
            outcome=RepairOutcome.REJECTED,
            can_accept=False,
            rejection_reasons=["protected_region_intact"],
        )
        with pytest.raises(PermissionError):
            sess.accept_preview()

        # Stale preview guard blocks double/out-of-date acceptance
        sess.active_preview = RepairPreviewResult(
            proposal_id="p_stale",
            cluster_id="c1",
            defect_class="degenerate_triangles",
            operation_name="clean_degenerate_geometry",
            risk_tier="T0",
            base_mesh_path=str(mesh),
            base_mesh_sha256="deadbeef" * 8,
            preview_glb_path=str(mesh),
            outcome=RepairOutcome.FULLY_REPAIRED,
            can_accept=True,
        )
        with pytest.raises(RuntimeError, match="stale"):
            sess.accept_preview()
    finally:
        proj.close()


def test_branching_checkpoint_timeline_persists_across_restart(tmp_path: Path) -> None:
    proj_dir = tmp_path / "Projects" / "BranchTest"
    proj = ProjectManager.create(tmp_path / "Projects", "BranchTest")
    m0 = _make_sample_glb(proj.source_meshes_dir / "base.glb", radius=0.40)
    m1 = _make_sample_glb(tmp_path / "m1.glb", radius=0.42)
    m2 = _make_sample_glb(tmp_path / "m2.glb", radius=0.44)
    m3 = _make_sample_glb(tmp_path / "m3.glb", radius=0.38)
    orig_sha = compute_file_sha256(m0)

    sess = InteractiveRefinementSession(blender_executable="")
    sess.initialize_for_mesh(proj, m0)
    orig_id = sess.active_checkpoint_id

    # Accept v01
    sess.active_preview = RepairPreviewResult(
        proposal_id="p1",
        cluster_id="c1",
        defect_class="degenerate_triangles",
        operation_name="clean_degenerate_geometry",
        risk_tier="T0",
        base_mesh_path=str(m0),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m1),
        outcome=RepairOutcome.FULLY_REPAIRED,
        can_accept=True,
    )
    e1 = sess.accept_preview()

    # Accept v02
    sess.active_preview = RepairPreviewResult(
        proposal_id="p2",
        cluster_id="c2",
        defect_class="inconsistent_normals",
        operation_name="recalculate_normals",
        risk_tier="T0",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m2),
        outcome=RepairOutcome.FULLY_REPAIRED,
        can_accept=True,
    )
    e2 = sess.accept_preview()

    # Restore v01 without deleting v02, then branch v03 from v01
    sess.restore_checkpoint(e1.id)
    sess.active_preview = RepairPreviewResult(
        proposal_id="p3",
        cluster_id="c3",
        defect_class="duplicate_vertices",
        operation_name="remove_doubles_safe",
        risk_tier="T0",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path=str(m3),
        outcome=RepairOutcome.IMPROVED_BUT_INCOMPLETE,
        can_accept=True,
    )
    e3 = sess.accept_preview()
    assert e3.parent_id == e1.id

    # Save rejection history + protected region
    sess.active_preview = RepairPreviewResult(
        proposal_id="p_rej",
        cluster_id="c_rej",
        defect_class="excess_silhouette",
        operation_name="boolean_carve_region",
        risk_tier="T2",
        base_mesh_path=str(sess.active_mesh_path),
        base_mesh_sha256=sess.active_mesh_sha256,
        preview_glb_path="",
        outcome=RepairOutcome.REJECTED,
        can_accept=False,
    )
    sess.reject_preview(reason="artist_declined_trim")
    sess.add_protected_region(
        ProtectedRegionSpec(label="Tail Base", bounds_3d_blender=[[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]])
    )
    proj.close()

    # Simulate full app restart: reopen ProjectManager & session
    proj2 = ProjectManager.open(proj_dir)
    try:
        sess2 = InteractiveRefinementSession(blender_executable="")
        sess2.initialize_for_mesh(proj2, m0)
        ids = {e.id for e in sess2.timeline}
        assert {orig_id, e1.id, e2.id, e3.id}.issubset(ids)
        assert sess2.active_checkpoint_id == e3.id
        assert len(sess2.rejections) == 1
        assert sess2.rejections[0].reason == "artist_declined_trim"
        assert len(sess2.protected_regions) == 1
        assert sess2.protected_regions[0].label == "Tail Base"
        # Immutable original untouched
        assert compute_file_sha256(m0) == orig_sha
        # Non-overwriting version export
        out1 = sess2.save_version_copy("refined")
        out2 = sess2.save_version_copy("refined")
        assert out1.exists() and out2.exists() and out1 != out2
    finally:
        proj2.close()


def test_managed_render_worker_recycling_triggers() -> None:
    pool = ManagedRenderWorker(max_rss_mb=500.0, max_jobs=3, idle_timeout_s=60.0)

    class _FakeBridge:
        def __init__(self) -> None:
            self.is_connected = True
            self.owned_pid = 999999
            self.disconnected = 0

        def disconnect(self, graceful: bool = True) -> None:
            self.disconnected += 1
            self.is_connected = False

        def emergency_stop(self) -> int:
            self.is_connected = False
            return 0

    fake = _FakeBridge()
    pool._bridge = fake  # type: ignore[assignment]
    pool.record_job_completed("j1", rss_override_mb=200.0)
    assert pool.should_recycle()[0] is False
    pool.record_job_completed("j2", rss_override_mb=620.0)
    need, reason = pool.should_recycle()
    assert need is True and "rss_limit_reached" in reason
    ev = pool.maybe_recycle_at_boundary()
    assert ev is not None
    assert fake.disconnected == 1
    assert pool.telemetry()["recycle_count"] == 1
    assert pool.telemetry()["jobs_completed"] == 0


def test_blender_sync_detects_manual_edit_conflict_and_disconnect(tmp_path: Path) -> None:
    glb = _make_sample_glb(tmp_path / "m.glb")
    sync = RefinedBlenderSyncManager()

    # Disconnected check never raises
    snap_off = sync.check_status(None)
    assert snap_off.state == "disconnected"

    # Fake bridge simulating a manual vertex edit changing fingerprint
    state = {"fp": "aaa111"}

    class _FakeSyncBridge:
        is_connected = True
        mode = SimpleNamespace(value="live")
        owned_pid = 1234

        def execute_tool(self, tool_name: str, params=None, timeout=None):
            if tool_name == "get_collection_fingerprint":
                return {"exists": True, "object_count": 1, "vertex_count": 42, "face_count": 80, "fingerprint": state["fp"]}
            if tool_name == "sync_refined_collection":
                state["fp"] = "bbb222"
                return {"fingerprint": {"fingerprint": state["fp"], "vertex_count": 42, "face_count": 80}, "imported_objects": ["Mesh"]}
            raise AssertionError(f"Unexpected tool: {tool_name}")

    fb = _FakeSyncBridge()
    res1 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_1")  # type: ignore[arg-type]
    assert res1["synced"] is True and res1["conflict"] is False

    # Simulate manual edit inside Blender -> conflict must block silent overwrite!
    state["fp"] = "manual_999"
    res2 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_2")  # type: ignore[arg-type]
    assert res2["synced"] is False and res2["conflict"] is True
    assert res2["reason"] == "manual_edits_detected"
    assert state["fp"] == "manual_999"

    # Explicit force overwrite succeeds after artist resolution
    res3 = sync.push_refined_mesh(fb, glb, checkpoint_id="ckpt_2", force_overwrite_manual=True)  # type: ignore[arg-type]
    assert res3["synced"] is True and res3["conflict"] is False

    # Registry includes new Phase 4D tools
    reg = build_default_tool_registry()
    for tname in ("get_collection_fingerprint", "sync_refined_collection", "export_collection_glb"):
        td = reg.get(tname)
        assert td is not None and td.implemented_in_phase1 is True


@pytest.mark.ui
def test_refine_workspace_ui_interactions_offscreen(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    qtbot.addWidget(win)

    proj = ProjectManager.create(tmp_path / "Projects", "RefineUI")
    mesh = _make_sample_glb(proj.source_meshes_dir / "hero.glb")
    proj.metadata.active_model_rel_path = str(mesh.relative_to(proj.root_dir))
    proj.save()
    win._set_active_project(proj)

    # BottomPanel indices 0-3 preserved + index 4 is Refine History
    assert win.bottom_panel.tabs.tabText(0) == "Jobs && History"
    assert win.bottom_panel.tabs.tabText(3) == "Hardware && VRAM"
    assert win.bottom_panel.tabs.tabText(4) == "Refine History"
    assert win.viewport_panel.ortho_btn.text() == "Persp"

    # Navigate to Refine Studio
    win.navigate_to("refine")
    assert win.right_panel.tabs.currentWidget() is win.right_panel.refine_panel
    assert win.bottom_panel.tabs.currentWidget() is win.bottom_panel.refine_timeline

    # Switch approval modes safely
    rf = win.right_panel.refine_panel
    idx_safe = rf.mode_combo.findData(ApprovalMode.SUPERVISED_AUTO_SAFE)
    if idx_safe < 0:
        idx_safe = rf.mode_combo.findData(ApprovalMode.SUPERVISED_AUTO_SAFE.value)
    assert idx_safe >= 0
    rf.mode_combo.setCurrentIndex(idx_safe)
    assert win.refine_session.approval_mode == ApprovalMode.SUPERVISED_AUTO_SAFE

    # Add protected region programmatically and verify overlay tracking
    win.refine_session.add_protected_region(
        ProtectedRegionSpec(label="Horn", bounds_3d_blender=[[-0.2, -0.2, 0.2], [0.2, 0.2, 0.5]])
    )
    win._refresh_refine_ui()
    assert len(win.viewport_panel.viewport._protected_boxes) == 1

    # Distraction-free Expand Viewport toggle works cleanly (use isHidden since win isn't shown offscreen)
    win.viewport_panel.expand_btn.setChecked(True)
    assert win.left_panel.isHidden()
    assert win.right_panel.isHidden()
    assert win.bottom_panel.isHidden()
    win.viewport_panel.expand_btn.setChecked(False)
    assert not win.left_panel.isHidden()
    assert not win.right_panel.isHidden()
    assert not win.bottom_panel.isHidden()

    # Check Wipe compare combo exists at index 3
    assert win.viewport_panel.compare_mode_combo.itemData(3) == "wipe"
    win.close()


def test_declined_maskless_deform_proposal_blocked_by_authority_and_session(tmp_path: Path) -> None:
    """Declined/maskless deform_localized_region proposals must never pass authority or run Blender."""
    from forge3d.inspection.agent_interface import CorrectionAttemptTracker
    from forge3d.refinement.authority import authorize_repair
    from forge3d.refinement.schemas import (
        DefectCluster,
        EvidenceQuality,
        OperationRiskTier,
        RefinementBudget,
        RepairProposal,
    )
    from forge3d.refinement.schemas import AlignmentCompatibilityResult

    cls = DefectCluster(
        cluster_id="cls_decl",
        defect_class="contour_deviation",
        region_label="Left View (lower anatomical left)",
        primary_view="left",
        corroborating_views=["left", "right"],
        evidence_tier=EvidenceTier.TIER_1_VERIFIED,
        evidence_quality=EvidenceQuality.CV_CORROBORATED,
        localization_class=LocalizationAccuracyClass.PROJECTED_DEPTH_VERIFIED,
    )
    hollow_prop = RepairProposal(
        cluster_id="cls_decl",
        defect_class="contour_deviation",
        operation_name="deform_localized_region",
        risk_tier=OperationRiskTier.T2,
        params={"decline_reasons": ["defect_class_not_deform_eligible:contour_deviation"], "conflict_detected": False},
        requires_reference_alignment=True,
    )
    dec = authorize_repair(
        cls,
        hollow_prop,
        ApprovalMode.APPROVE_EACH,
        CorrectionAttemptTracker(),
        RefinementBudget(),
        alignment_result=AlignmentCompatibilityResult(compatible=True),
        human_approved_proposal=True,
    )
    assert dec.authorized is False
    assert any("unsafe_or_missing_deformation_plan" in r for r in dec.blocking_reasons)

    # Also verify session.generate_preview refuses to launch Blender for a declined/maskless proposal
    proj = ProjectManager.create(tmp_path / "Projects", "DeclDeformTest")
    try:
        mesh = _make_sample_glb(proj.source_meshes_dir / "asset.glb")
        sess = InteractiveRefinementSession(blender_executable="", approval_mode=ApprovalMode.SUGGEST_ONLY)
        sess.initialize_for_mesh(proj, mesh)
        sess.proposals = [
            ProposalViewItem(
                proposal_id=hollow_prop.proposal_id,
                cluster_key="contour_deviation:left:lower_left",
                cluster_id=cls.cluster_id,
                title="Positional / Curvature Shift",
                description="Declined test proposal",
                defect_class="contour_deviation",
                region_label=cls.region_label,
                operation_name="deform_localized_region",
                operation_label="Localized contour deformation / shift",
                risk_tier="T2",
                evidence_tier=cls.evidence_tier.value,
                evidence_quality=cls.evidence_quality.value,
                localization_class=cls.localization_class.value,
                base_mesh_sha256=sess.active_mesh_sha256,
                cluster=cls,
                proposal=hollow_prop,
            )
        ]
        prev = sess.generate_preview(hollow_prop.proposal_id, explicit_human_approval=True)
        assert prev.can_accept is False
        assert prev.outcome == RepairOutcome.REQUIRES_HUMAN_REVIEW
        assert any("deformation_plan_declined" in r for r in prev.rejection_reasons)
        assert prev.operation_label == "Localized contour deformation / shift"
        assert prev.proposal_title == "Positional / Curvature Shift"
    finally:
        proj.close()


@pytest.mark.ui
def test_refine_panel_preserves_selection_and_shows_shape_diagnostics(qtbot) -> None:
    """Refreshing proposals after preview must keep the selected T2 row and display real diagnostics."""
    from forge3d.ui.widgets.refine_panel import RefineWorkspacePanel

    panel = RefineWorkspacePanel()
    qtbot.addWidget(panel)

    p0 = ProposalViewItem(
        proposal_id="pid_t0",
        cluster_key="degenerate_triangles::",
        cluster_id="cls_001",
        title="Collapsed / Zero-Area Triangles",
        description="5 zero-area triangles",
        defect_class="degenerate_triangles",
        region_label="Global",
        source_label="Measured Geometry",
        risk_tier="T0",
        operation_name="clean_degenerate_geometry",
        operation_label="Collapse degenerate triangles (safe)",
        evidence_tier=EvidenceTier.TIER_1_VERIFIED.value,
        evidence_quality="measured_exact",
        localization_class="exact_indices",
        eligible=True,
    )
    p1 = ProposalViewItem(
        proposal_id="pid_t2",
        cluster_key="contour_deviation:left:lower_left",
        cluster_id="cls_005",
        title="Positional / Curvature Shift",
        description="Paired tail shift",
        defect_class="contour_deviation",
        region_label="Left View (lower anatomical left)",
        source_label="Reference CV",
        risk_tier="T2",
        operation_name="deform_localized_region",
        operation_label="Localized contour deformation / shift",
        evidence_tier=EvidenceTier.TIER_2_SUSPECTED.value,
        evidence_quality="cv_single_view",
        localization_class="projected_depth_verified",
        eligible=True,
        plan_diagnostics={
            "mode": "contour_pull",
            "control_point_count": 33,
            "displacement_scale_norm": 0.015,
            "falloff_radius_norm": 0.09,
            "direction_blender": [0.0, -0.38, 0.92],
        },
    )

    panel.set_proposals([p0, p1])
    panel.queue_list.setCurrentRow(1)
    assert panel._selected_item is not None and panel._selected_item.proposal_id == "pid_t2"

    # Refresh with explicit select_proposal_id (and verify camera-focus signal is NOT re-emitted needlessly)
    emitted: list[str] = []
    panel.proposal_selected.connect(lambda it: emitted.append(it.proposal_id))
    panel.set_proposals([p0, p1], select_proposal_id="pid_t2")
    assert panel.queue_list.currentRow() == 1
    assert panel._selected_item is not None and panel._selected_item.proposal_id == "pid_t2"
    assert emitted == []
    assert "mode=contour_pull" in panel.adv_lbl.text()

    prev = RepairPreviewResult(
        proposal_id="pid_t2",
        cluster_id="cls_005",
        defect_class="contour_deviation",
        operation_name="deform_localized_region",
        risk_tier="T2",
        proposal_title="Positional / Curvature Shift",
        region_label="Left View (lower anatomical left)",
        operation_label="Localized contour deformation / shift",
        base_mesh_path="base.glb",
        base_mesh_sha256="abc",
        outcome=RepairOutcome.REJECTED,
        can_accept=False,
        metrics_before={"degenerate_triangles": 5, "duplicate_vertices": 0, "mean_iou": 0.8856},
        metrics_after={"degenerate_triangles": 5, "duplicate_vertices": 0, "mean_iou": 0.8937},
        rejection_reasons=["early_reject:no_vertices_moved"],
        tool_diagnostics={
            "target_vertex_count": 0,
            "transition_vertex_count": 0,
            "locked_vertex_count": 770501,
            "moved_vertex_count": 0,
            "max_actual_displacement_norm": 0.0,
            "max_edge_stretch_ratio": 1.0,
            "min_edge_shrink_ratio": 1.0,
            "inverted_faces_count": 0,
        },
        operation_ms=1200.0,
        eval_ms=50.0,
    )
    panel.set_preview(prev)
    txt = panel.prev_summary_lbl.text()
    assert "Localized contour deformation / shift" in txt
    assert "Positional / Curvature Shift" in txt
    assert "moved 0" in txt
    assert "early_reject:no_vertices_moved" in txt
    # Unchanged hygiene counts should not clutter a rejected shape-op summary
    assert "Degenerate:" not in txt


def test_paired_contour_deviation_plan_builds_anchors_and_rejects_opposite_conflict(tmp_path: Path) -> None:
    """contour_deviation must build a safe dual-flank contour_pull plan when views agree, and decline on conflict."""
    import json
    from PIL import Image
    from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderResult
    from forge3d.inspection.schemas import ReferenceComparisonSummary, RegistrationTransform, ViewComparisonResult
    from forge3d.refinement.schemas import DefectCluster, EvidenceQuality
    from forge3d.refinement.silhouette_solver import build_silhouette_correction_plan

    # Simple subdivided bar extending along +Y in Blender coords, slightly drooped in -Z
    m = trimesh.creation.box(extents=[0.16, 0.80, 0.16]).subdivide().subdivide()
    # Export with glTF Y-up convention matching Forge3D (Blender X,Y,Z -> glTF X,Z,-Y)
    v_bl = np.asarray(m.vertices, dtype=np.float64)
    v_gl = np.column_stack([v_bl[:, 0], v_bl[:, 2], -v_bl[:, 1]])
    m_gl = trimesh.Trimesh(vertices=v_gl, faces=m.faces, process=False)
    glb = tmp_path / "bar.glb"
    m_gl.export(str(glb))

    res = 256
    ortho = 1.6
    # Minimal orthographic camera matrices matching Blender's left (+X -> -X) & right (-X -> +X) views
    # Blender left view looks along -X: cam_right = (0, 1, 0), cam_up = (0, 0, 1), cam_fwd = (-1, 0, 0)
    mw_left = np.array([[0, 0, 1, 2], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    mw_right = np.array([[0, 0, -1, -2], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    pm = np.diag([2.0 / ortho, 2.0 / ortho, -0.1, 1.0])
    cam_data = {
        "resolution": res,
        "normalization": {"scale": 1.0, "offset": [0.0, 0.0, 0.0]},
        "cameras": {
            "left": {"camera_type": "ORTHO", "resolution": res, "ortho_scale": ortho, "matrix_world": mw_left.tolist(), "view_matrix": np.linalg.inv(mw_left).tolist(), "projection_matrix": pm.tolist()},
            "right": {"camera_type": "ORTHO", "resolution": res, "ortho_scale": ortho, "matrix_world": mw_right.tolist(), "view_matrix": np.linalg.inv(mw_right).tolist(), "projection_matrix": pm.tolist()},
        },
    }
    cam_path = tmp_path / "cameras.json"
    cam_path.write_text(json.dumps(cam_data), encoding="utf-8")

    def _save_mask(path: Path, y0: int, y1: int, x0: int, x1: int) -> None:
        arr = np.zeros((res, res, 4), dtype=np.uint8)
        arr[y0:y1, x0:x1, :] = 255
        Image.fromarray(arr, mode="RGBA").save(path)

    # Rendered box spans y=[-0.08..0.08] -> py=[115..141], x=[-0.40..0.40] -> px=[64..192]
    sil_l = tmp_path / "left_sil.png"
    ref_l = tmp_path / "left_ref.png"
    sil_r = tmp_path / "right_sil.png"
    ref_r_agree = tmp_path / "right_ref_agree.png"
    ref_r_conflict = tmp_path / "right_ref_conflict.png"
    _save_mask(sil_l, 114, 142, 63, 193)
    _save_mask(ref_l, 98, 126, 63, 193)          # shifted UP (+Z) by 16 px
    _save_mask(sil_r, 114, 142, 63, 193)
    _save_mask(ref_r_agree, 98, 126, 63, 193)    # agrees: shifted UP (+Z)
    _save_mask(ref_r_conflict, 130, 158, 63, 193)  # conflicts: shifted DOWN (-Z)

    ren = InspectionRenderResult(
        cache_key="syn",
        output_dir=tmp_path,
        cameras_json_path=cam_path,
        views=list(CORE_ORTHO_VIEWS),
        passes=["silhouette"],
        files={"left": {"silhouette": sil_l}, "right": {"silhouette": sil_r}},
        cameras=cam_data["cameras"],
        normalization=cam_data["normalization"],
        resolution=res,
        cache_hit=True,
        duration_seconds=0.0,
    )
    cls = DefectCluster(
        cluster_id="cls_cd",
        defect_class="contour_deviation",
        region_label="Left View (tail)",
        primary_view="left",
        corroborating_views=["left"],
        bbox_2d_norm=[0.20, 0.35, 0.80, 0.62],
        bboxes_by_view={"left": [0.20, 0.35, 0.80, 0.62]},
        evidence_tier=EvidenceTier.TIER_2_SUSPECTED,
        evidence_quality=EvidenceQuality.CV_SINGLE_VIEW,
        localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
    )

    def _make_comp(right_ref: Path) -> ReferenceComparisonSummary:
        return ReferenceComparisonSummary(
            views=[
                ViewComparisonResult(
                    view="left", reference_path=str(ref_l), render_path=str(sil_l), silhouette_path=str(sil_l),
                    silhouette_iou=0.45, alignment_confidence=0.90,
                    registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=0.90),
                ),
                ViewComparisonResult(
                    view="right", reference_path=str(right_ref), render_path=str(sil_r), silhouette_path=str(sil_r),
                    silhouette_iou=0.45, alignment_confidence=0.90,
                    registration=RegistrationTransform(scale=1.0, tx=0.0, ty=0.0, confidence=0.90),
                ),
            ],
            mean_silhouette_iou=0.45,
        )

    plan_ok = build_silhouette_correction_plan(
        cluster=cls, mesh_path=glb, render_result=ren, comparison=_make_comp(ref_r_agree),
    )
    assert plan_ok.safe is True
    assert plan_ok.mode == "contour_pull"
    assert plan_ok.mask_spec is not None
    assert len(plan_ok.control_points) >= 4
    assert any("ex_anc=" in n and "mi_anc=" in n and "ex_anc=0" not in n and "mi_anc=0" not in n for n in plan_ok.notes)
    assert plan_ok.direction_blender[2] > 0.7  # shifted UP (+Z in Blender)
    assert set(plan_ok.corroborating_views) == {"left", "right"}

    plan_bad = build_silhouette_correction_plan(
        cluster=cls, mesh_path=glb, render_result=ren, comparison=_make_comp(ref_r_conflict),
    )
    assert plan_bad.safe is False
    assert plan_bad.conflict_detected is True
    assert any("conflicting_multiview_evidence" in r for r in plan_bad.decline_reasons)
