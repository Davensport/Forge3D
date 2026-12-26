"""Milestone 3C tests: depth-aware 2D->3D projection, schemas, storage, scoring, exports, agent API, and Inspect UI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.inspection.agent_interface import (
    CorrectionAttemptTracker,
    detect_regression,
    evaluate_before_after,
    identify_reconstruction_candidates,
    select_highest_priority_defect,
)
from forge3d.inspection.exporter import export_report_html, export_report_json
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.regions import build_default_geometric_regions, project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderConfig, render_inspection_for_mesh
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingSourceType,
    FindingStatus,
    InspectionFinding,
    InspectionReport,
)
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.inspection.storage import (
    load_inspection_report,
    save_inspection_report,
    update_finding_review_state,
)
from forge3d.project.manager import ProjectManager


@pytest.mark.blender
def test_depth_aware_projection_excludes_occluded_back_faces(tmp_path: Path) -> None:
    """Verify projecting a centered front-view bbox selects front (-Y) faces ONLY, never back (+Y) faces."""
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender not installed")

    # Export a clean solid cube centered at origin (GLB Y-up == Blender Z-up)
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    glb_path = tmp_path / "cube.glb"
    box.export(str(glb_path))

    res = render_inspection_for_mesh(
        glb_path,
        installs[0].executable,
        tmp_path / "cache",
        config=InspectionRenderConfig(views=["front"], passes=["clay", "depth"], resolution=512),
    )
    depth_p = res.get_pass("front", "depth")
    assert depth_p is not None

    # Centered front box should hit front face (Blender y < 0, which in glTF Y-up is z > 0!)
    fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
        glb_path,
        res.cameras_json_path,
        "front",
        [0.35, 0.35, 0.65, 0.65],
        depth_png_path=depth_p,
    )
    assert len(fidx) > 0
    assert conf > 0.8
    assert b_bounds is not None and g_bounds is not None
    # Strictly front side in Blender (y < 0); NO back faces (y > 0) included!
    assert b_bounds[1][1] < -0.4, f"Expected strictly front faces (y<-0.4), got b_bounds={b_bounds}"
    # Correspondingly in glTF Y-up (gz = -by), gz must be > 0.4!
    assert g_bounds[0][2] > 0.4, f"Expected strictly front glTF faces (z>0.4), got g_bounds={g_bounds}"


def test_report_persistence_review_export_scoring_and_agent_api(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    mesh_p = tmp_path / "prop.glb"
    box.export(str(mesh_p))
    geo = inspect_mesh_geometry(mesh_p)

    # Without VLM, semantic indicators MUST report N/A (value=None)
    sc = compute_quality_scorecard(geo=geo, comparison=None, findings=[], vision_ran=False)
    assert sc.get("mesh_integrity") is not None and sc.get("mesh_integrity").value == 100.0
    assert sc.get("feature_completeness") is not None and sc.get("feature_completeness").value is None
    assert sc.get("feature_completeness").display_text == "N/A"
    assert sc.get("silhouette_agreement") is not None and sc.get("silhouette_agreement").display_text == "N/A"

    regions = build_default_geometric_regions(mesh_p, AssetCategory.CHARACTER)
    assert any(r.suitable_for_regional_reconstruction for r in regions)
    head_reg = regions[0]

    f_high = InspectionFinding(
        category="facial_features",
        region_id=head_reg.region_id,
        region_label=head_reg.label,
        description="Mouth contour undefined.",
        severity=FindingSeverity.HIGH,
        confidence=0.85,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="vlm_inspection",
        recommended_correction="Sculpt lip crease.",
        suggested_blender_tool="sculpt_draw",
    )
    f_low = InspectionFinding(
        category="components",
        region_label="Global",
        description="Informational multi-part note.",
        severity=FindingSeverity.INFORMATIONAL,
        confidence=1.0,
        source_type=FindingSourceType.MEASURED_GEOMETRY,
        detection_method="union_find",
    )
    proj = ProjectManager.create(tmp_path / "Projects", "InspTest", asset_category=AssetCategory.CHARACTER)
    try:
        rep = InspectionReport(
            project_name="InspTest",
            mesh_path=str(mesh_p),
            mesh_sha256=geo.mesh_sha256,
            asset_category=AssetCategory.CHARACTER,
            inspection_mode="full",
            geometry=geo,
            regions=regions,
            findings=[f_high, f_low],
            scorecard=compute_quality_scorecard(geo, None, [f_high, f_low], vision_ran=True),
            vision_status="completed",
        )
        jp = save_inspection_report(rep, project=proj)
        assert jp.exists()
        loaded = load_inspection_report(jp)
        assert loaded.report_id == rep.report_id
        assert len(loaded.findings) == 2

        # Review state update persists without regenerating model
        update_finding_review_state(loaded, f_high.id, FindingStatus.CONFIRMED, "Verified visually", project=proj)
        reloaded = load_inspection_report(jp)
        assert reloaded.findings[0].status == FindingStatus.CONFIRMED

        # Export JSON & HTML
        out_json = export_report_json(reloaded, tmp_path / "out_report.json")
        out_html = export_report_html(reloaded, tmp_path / "out_report.html")
        assert json.loads(out_json.read_text(encoding="utf-8"))["report_id"] == rep.report_id
        html_txt = out_html.read_text(encoding="utf-8")
        assert "Forge3D Inspection Report" in html_txt
        assert "Mouth contour undefined" in html_txt

        # Agent advisory interfaces
        top = select_highest_priority_defect(reloaded)
        assert top is not None and top.id == f_high.id
        cand_regs = identify_reconstruction_candidates(reloaded)
        assert any(r.region_id == head_reg.region_id for r in cand_regs)

        # Regression detection
        worse = reloaded.model_copy(deep=True)
        worse.report_id = "insp_worse"
        worse.geometry.non_manifold_edge_count = 40  # type: ignore[union-attr]
        worse.scorecard = compute_quality_scorecard(worse.geometry, None, worse.findings, vision_ran=True)
        diff = evaluate_before_after(reloaded, worse)
        assert detect_regression(diff) is True

        # Stall tracker
        tr = CorrectionAttemptTracker(max_attempts_per_target=2)
        assert not tr.is_stalled("head")
        tr.record_attempt("head", False)
        assert not tr.is_stalled("head")
        tr.record_attempt("head", False)
        assert tr.is_stalled("head")
        tr.record_attempt("head", True)
        assert not tr.is_stalled("head")
    finally:
        proj.close()


@pytest.mark.ui
def test_inspection_panel_ui_and_review_state(qtbot, tmp_path: Path) -> None:
    from forge3d.ui.widgets.inspection_panel import InspectionPanel

    panel = InspectionPanel()
    qtbot.addWidget(panel)
    f = InspectionFinding(
        category="mesh_integrity",
        region_label="Global",
        description="Test non-manifold defect",
        severity=FindingSeverity.HIGH,
        confidence=1.0,
        source_type=FindingSourceType.MEASURED_GEOMETRY,
        detection_method="test",
    )
    rep = InspectionReport(
        mesh_path=str(tmp_path / "x.glb"),
        findings=[f],
        scorecard=compute_quality_scorecard(None, None, [f], vision_ran=False),
    )
    panel.set_report(rep)
    assert panel.findings_list.count() == 1
    assert panel._ind_labels["feature_completeness"].text() == "N/A"
    panel.sev_filter.setCurrentIndex(panel.sev_filter.findData("low"))
    assert panel.findings_list.count() == 0
    panel.sev_filter.setCurrentIndex(0)
    assert panel.findings_list.count() == 1
