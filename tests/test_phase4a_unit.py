"""Tier 1 — Fast deterministic & unit tests for Milestone 4A refinement architecture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.inspection.agent_interface import CorrectionAttemptTracker
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.schemas import (
    AsymmetryComparisonResult,
    FindingSeverity,
    FindingSourceType,
    FindingStatus,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
    RegistrationTransform,
    ViewComparisonResult,
)
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.authority import (
    OPERATION_RISK_TIERS,
    authorize_repair,
    check_reference_alignment_compatibility,
)
from forge3d.refinement.clustering import consolidate_findings_to_clusters
from forge3d.refinement.evaluator import evaluate_repair_candidate
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    CutterVolumeSpec,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairProposal,
)
from forge3d.tools.registry import build_default_tool_registry


def _make_box_glb(path: Path, extents=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Path:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="glb")
    return path


def test_tool_registry_phase4a_tools_validate() -> None:
    reg = build_default_tool_registry()
    for name in (
        "clean_degenerate_geometry",
        "remove_doubles_safe",
        "recalculate_normals",
        "fill_small_holes",
        "remove_small_floaters_guarded",
        "boolean_carve_region",
    ):
        td = reg.get(name)
        assert td is not None and td.implemented_in_phase1 is True
    assert reg.validate_call("clean_degenerate_geometry", {"max_face_drop_ratio": 0.01})["max_face_drop_ratio"] == 0.01
    assert reg.validate_call("remove_doubles_safe", {"preserve_uv_seams": True})["preserve_uv_seams"] is True
    assert reg.validate_call("fill_small_holes", {"max_sides": 12})["max_sides"] == 12
    assert reg.validate_call("boolean_carve_region", {"cutter_kind": "contour_prism", "solver": "EXACT"})["solver"] == "EXACT"
    with pytest.raises(ValueError):
        reg.validate_call("boolean_carve_region", {"solver": "BOGUS"})


def test_ai_only_never_authorized_even_with_high_confidence_and_t2_mode() -> None:
    ai_f = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Right ornament",
        description="VLM claims extra gem on right side.",
        severity=FindingSeverity.HIGH,
        confidence=0.99,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5",
        view_name="front",
        bbox_2d_norm=[0.2, 0.2, 0.4, 0.4],
    )
    clusters = consolidate_findings_to_clusters([ai_f])
    assert len(clusters) == 1
    c = clusters[0]
    assert c.evidence_tier == EvidenceTier.TIER_3_AI_OBSERVATION
    assert c.evidence_quality == EvidenceQuality.AI_SEMANTIC_ONLY
    assert c.localization_class == LocalizationAccuracyClass.COARSE_BBOX_ONLY
    assert len(c.ai_notes) == 1

    prop = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class="extra_or_duplicated_component",
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    dec = authorize_repair(
        c,
        prop,
        ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(),
        RefinementBudget(),
        is_isolated_validation_fixture=True,
    )
    assert dec.authorized is False
    assert "ai_only_never_authorized" in dec.blocking_reasons
    assert dec.eligible_for_suggestion is False


def test_suggest_only_default_and_t2_blocked_on_real_user_projects() -> None:
    geo_f = InspectionFinding(
        category="mesh_integrity",
        description="Detected 10 degenerate triangles.",
        severity=FindingSeverity.LOW,
        confidence=1.0,
        source_type=FindingSourceType.MEASURED_GEOMETRY,
        detection_method="triangle_area_check",
        confirmed_defect=True,
        affected_face_indices=[1, 2, 3],
    )
    c = consolidate_findings_to_clusters([geo_f])[0]
    assert c.evidence_tier == EvidenceTier.TIER_1_VERIFIED
    p_t0 = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class=c.defect_class,
        operation_name="clean_degenerate_geometry",
        risk_tier=OPERATION_RISK_TIERS["clean_degenerate_geometry"],
    )
    # Default SUGGEST_ONLY never executes
    d_sug = authorize_repair(c, p_t0, ApprovalMode.SUGGEST_ONLY, CorrectionAttemptTracker(), RefinementBudget())
    assert d_sug.authorized is False
    assert "suggest_only_mode" in d_sug.blocking_reasons

    # Verified defect does NOT authorize unrelated tool!
    p_wrong = RepairProposal(
        cluster_id=c.cluster_id,
        defect_class=c.defect_class,
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    d_wrong = authorize_repair(c, p_wrong, ApprovalMode.CONTROLLED_VALIDATION_T2, CorrectionAttemptTracker(), RefinementBudget(), is_isolated_validation_fixture=True)
    assert d_wrong.authorized is False
    assert any("operation_not_eligible_for_defect" in r for r in d_wrong.blocking_reasons)

    # T2 blocked on real user projects even when defect is Tier 1 Verified
    cv_f = InspectionFinding(
        category="filled_opening",
        description="Measured filled opening",
        confidence=0.9,
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:filled_opening",
        view_name="front",
        bbox_2d_norm=[0.3, 0.3, 0.7, 0.7],
        supporting_evidence=["area_ratio=0.10", "alignment_conf=0.90"],
    )
    c_cv = consolidate_findings_to_clusters([cv_f])[0]
    p_t2 = RepairProposal(
        cluster_id=c_cv.cluster_id,
        defect_class="filled_opening",
        operation_name="boolean_carve_region",
        risk_tier=OperationRiskTier.T2,
        requires_reference_alignment=True,
        cutter_spec=CutterVolumeSpec(safe=True),
    )
    comp_ok = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="c.png",
                registration=RegistrationTransform(confidence=0.92),
                alignment_confidence=0.92, proportion_band_agreement=0.95,
                ref_aspect_ratio=1.0, render_aspect_ratio=1.0,
            )
        ]
    )
    al_ok = check_reference_alignment_compatibility(comp_ok, ["front"], known_aligned_camera=True)
    d_real = authorize_repair(
        c_cv, p_t2, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        alignment_result=al_ok, is_isolated_validation_fixture=False,
    )
    assert d_real.authorized is False
    assert "t2_blocked_on_real_user_project" in d_real.blocking_reasons

    d_fix = authorize_repair(
        c_cv, p_t2, ApprovalMode.CONTROLLED_VALIDATION_T2,
        CorrectionAttemptTracker(), RefinementBudget(),
        alignment_result=al_ok, is_isolated_validation_fixture=True,
    )
    assert d_fix.authorized is True


def test_cluster_consolidation_merges_opposite_views_and_preserves_ai_notes() -> None:
    f_front = InspectionFinding(
        category="excess_silhouette",
        description="Excess on front right",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:excess_silhouette",
        view_name="front",
        bbox_2d_norm=[0.1, 0.2, 0.3, 0.6],
        supporting_evidence=["side=anatomical_right", "area_ratio=0.08", "alignment_conf=0.88"],
    )
    f_back = InspectionFinding(
        category="excess_silhouette",
        description="Excess on back right",
        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
        detection_method="hybrid_cv:excess_silhouette",
        view_name="back",
        bbox_2d_norm=[0.7, 0.22, 0.9, 0.58],
        supporting_evidence=["side=anatomical_right", "area_ratio=0.09", "alignment_conf=0.86"],
    )
    f_vlm = InspectionFinding(
        category="extra_or_duplicated_component",
        description="Duplicate right exhaust stack",
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5",
        view_name="front",
        bbox_2d_norm=[0.12, 0.22, 0.28, 0.56],
    )
    clusters = consolidate_findings_to_clusters([f_vlm, f_front, f_back])
    assert len(clusters) == 1
    c = clusters[0]
    assert set(c.corroborating_views) == {"front", "back"}
    assert len(c.linked_finding_ids) == 3
    assert len(c.ai_notes) == 1
    assert c.evidence_tier == EvidenceTier.TIER_1_VERIFIED
    # Deterministic CV bbox wins over VLM bbox
    assert c.bbox_2d_norm == [0.1, 0.2, 0.3, 0.6]


def test_alignment_rejection_on_perspective_distortion_and_low_conf() -> None:
    bad_comp = ReferenceComparisonSummary(
        views=[
            ViewComparisonResult(
                view="front", reference_path="r.png", render_path="c.png",
                alignment_confidence=0.61, low_confidence=True,
                ref_aspect_ratio=1.0, render_aspect_ratio=0.72,
                proportion_band_agreement=0.68,
                proportion_band_widths_ref=[0.8, 0.8, 0.8, 0.8, 0.8],
                proportion_band_widths_render=[0.4, 0.6, 0.8, 0.9, 1.0],
            )
        ]
    )
    res = check_reference_alignment_compatibility(bad_comp, ["front"], known_aligned_camera=False)
    assert res.compatible is False
    assert any("perspective_distortion" in r for r in res.reasons)
    assert any("alignment_confidence_too_low" in r for r in res.reasons)


def test_sandbox_immutable_guard_atomic_promotion_and_retention(tmp_path: Path) -> None:
    raw_dir = tmp_path / "meshes" / "generated_raw"
    raw_dir.mkdir(parents=True)
    orig = _make_box_glb(raw_dir / "hero.glb")
    orig_sha = compute_file_sha256(orig)

    sb = WorkingCopySandbox(
        work_root=tmp_path / "work",
        run_id="rrun_test",
        original_mesh_path=orig,
        immutable_dirs=[raw_dir],
    )
    with pytest.raises(PermissionError):
        sb.assert_not_immutable_path(orig)
    with pytest.raises(PermissionError):
        sb.assert_not_immutable_path(raw_dir / "tamper.glb")

    cand = _make_box_glb(sb.create_candidate_dir(1) / "cand.glb", extents=(2.0, 1.0, 1.0))
    promoted, new_sha = sb.promote_candidate_atomically(cand, None, step_index=1)
    assert promoted.exists() and new_sha != orig_sha
    assert sb.require_original_intact("unit") == orig_sha

    # Ensure prune never deletes base_snapshot or accepted_current
    for i in range(5):
        (sb.checkpoints_dir / f"step_{i:03d}_pre.blend").write_bytes(b"blend")
    sb.prune_work_artifacts(max_checkpoints_retained=2)
    assert sb.base_glb_path.exists()
    assert sb.accepted_glb_path.exists()
    assert len(list(sb.checkpoints_dir.glob("*.blend"))) == 2


def test_evaluator_blocks_regression_even_when_target_metric_improves(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "orig.glb")
    p_bef = _make_box_glb(tmp_path / "bef.glb")
    p_aft = _make_box_glb(tmp_path / "aft.glb", center=(0.5, 0.0, 0.0))  # shifted -> damages locked region!

    g_orig = inspect_mesh_geometry(p_orig)
    g_bef = g_orig.model_copy(update={"degenerate_triangle_count": 5, "non_manifold_edge_count": 0})
    g_aft = g_orig.model_copy(update={"degenerate_triangle_count": 0, "non_manifold_edge_count": 3})  # regressed!

    c = DefectCluster(defect_class="degenerate_triangles")
    prot = [ProtectedRegionSpec(label="center_box", bounds_3d_blender=[[-0.6, -0.6, -0.6], [0.6, 0.6, 0.6]])]
    verdict = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry",
        cluster=c,
        before_geo=g_bef,
        after_geo=g_aft,
        original_geo=g_orig,
        before_mesh_path=p_bef,
        after_mesh_path=p_aft,
        original_mesh_path=p_orig,
        protected_regions=prot,
    )
    assert verdict.accepted is False
    assert any(r.startswith("no_non_manifold_regression:") for r in verdict.rejection_reasons)
    assert any(r.startswith("protected_region_intact:") for r in verdict.rejection_reasons)


def test_sqlite_refinement_persistence_and_crash_recovery(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path, "CrashRecoveryTest")
    try:
        orig = _make_box_glb(proj.generated_raw_meshes_dir / "asset.glb")
        sb = WorkingCopySandbox(
            work_root=proj.refinement_work_dir,
            run_id="rrun_crash",
            original_mesh_path=orig,
        )
        sb.create_candidate_dir(1).joinpath("partial.tmp").write_bytes(b"partial")
        sb.update_journal(run_status="running", active_tx_state="executing", active_step_id="rstep_1")
        proj.db.upsert_refinement_run(
            {
                "id": "rrun_crash",
                "project_name": proj.metadata.name,
                "original_mesh_path": str(orig),
                "original_sha256": sb.original_sha256,
                "status": "running",
                "approval_mode": "bounded_auto_verified",
            }
        )
        proj.db.upsert_refinement_step(
            {
                "id": "rstep_1",
                "run_id": "rrun_crash",
                "step_index": 1,
                "operation_name": "clean_degenerate_geometry",
                "tx_state": "executing",
                "verdict": "pending",
            }
        )

        # Simulate restart recovery scan & apply
        rep = scan_project_for_recovery(proj)
        assert rep.has_recoverable_items
        assert len(rep.incomplete_refinement_runs) == 1

        res = apply_project_recovery(proj, rep)
        assert len(res["recovered_refinements"]) == 1
        rec = res["recovered_refinements"][0]
        assert rec["original_integrity_verified"] is True
        assert rec["cleaned_candidate_dirs"] == 1

        run_row = proj.db.get_refinement_run("rrun_crash")
        assert run_row is not None and run_row["status"] == "recovered_rolled_back"
        assert run_row["recovery_count"] == 1
        steps = proj.db.list_refinement_steps("rrun_crash")
        assert steps[0]["tx_state"] == "recovered_rolled_back"
        assert steps[0]["rollback_reason"] == "crash_or_restart_recovery"
    finally:
        proj.close()


def test_prune_checkpoints_preserves_last_recoverable_checkpoint(tmp_path: Path) -> None:
    from forge3d.core.models import CheckpointRecord

    proj = ProjectManager.create(tmp_path, "CkptProtectTest")
    try:
        p1 = proj.checkpoints_dir / "c1.blend"
        p1.write_bytes(b"blend1")
        proj.record_checkpoint(CheckpointRecord(id="c1", label="only", blend_path=str(p1)))
        removed = proj.prune_checkpoints(max_keep=0)
        assert removed == 0
        assert p1.exists()
    finally:
        proj.close()


def test_evaluator_spatial_self_intersection_check(tmp_path: Path) -> None:
    p_orig = _make_box_glb(tmp_path / "si_orig.glb", extents=(1.0, 1.0, 1.0))
    p_bef = _make_box_glb(tmp_path / "si_bef.glb", extents=(1.0, 1.0, 1.0))
    p_aft = _make_box_glb(tmp_path / "si_aft.glb", extents=(1.0, 1.0, 1.0))
    g_base = inspect_mesh_geometry(p_orig)
    c = DefectCluster(defect_class="degenerate_triangles")

    # 1. Strict fail when before_si == 0 and after_si > 0
    g_bef0 = g_base.model_copy(update={"degenerate_triangle_count": 2, "self_intersection_pair_count": 0, "self_intersection_face_indices": []})
    g_aft0 = g_base.model_copy(update={"degenerate_triangle_count": 0, "self_intersection_pair_count": 1, "self_intersection_face_indices": [0]})
    v0 = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry", cluster=c,
        before_geo=g_bef0, after_geo=g_aft0, original_geo=g_base,
        before_mesh_path=p_bef, after_mesh_path=p_aft, original_mesh_path=p_orig,
    )
    assert not v0.accepted
    assert any("no_self_intersection_regression" in r for r in v0.rejection_reasons)

    # 2. Strict fail when a NEW SI zone appears far from existing SI faces
    p_aft_far = _make_box_glb(tmp_path / "si_aft_far.glb", extents=(1.0, 1.0, 1.0), center=(2.0, 0.0, 0.0))
    g_bef1 = g_base.model_copy(update={"degenerate_triangle_count": 2, "self_intersection_pair_count": 4, "self_intersection_face_indices": [0]})
    g_aft1 = g_base.model_copy(update={"degenerate_triangle_count": 0, "self_intersection_pair_count": 5, "self_intersection_face_indices": [0]})
    v1 = evaluate_repair_candidate(
        operation_name="clean_degenerate_geometry", cluster=c,
        before_geo=g_bef1, after_geo=g_aft1, original_geo=g_base,
        before_mesh_path=p_bef, after_mesh_path=p_aft_far, original_mesh_path=p_orig,
    )
    assert not v1.accepted
    assert any("new_self_intersection_zone_created" in r for r in v1.rejection_reasons)
