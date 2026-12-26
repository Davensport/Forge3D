"""Tier 2 — Real Blender 5.2 integration & rollback tests for Milestone 4A."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction


def _blender_exe() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed on this host.")
    return installs[0].executable


@pytest.mark.blender
def test_blender_repair_ops_attribute_and_safety_guards(tmp_path: Path) -> None:
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        # 1. clean_degenerate_geometry + remove_doubles_safe preserving two touching closed cubes
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "ShellA", "size": 1.0, "location": [0.0, 0.0, 0.5]})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "ShellB", "size": 1.0, "location": [1.0, 0.0, 0.5]})
        res_rd = bridge.execute_tool(
            "remove_doubles_safe",
            {"preserve_separate_closed_components": True, "preserve_uv_seams": True, "preserve_material_boundaries": True},
        )
        assert res_rd["stats"]["disconnected_components"] == 2

        # 2. boolean_carve_region refuses cutter overlapping protected_bounds_blender
        with pytest.raises(Exception, match="protected"):
            bridge.execute_tool(
                "boolean_carve_region",
                {
                    "cutter_kind": "box",
                    "center_blender": [0.0, 0.0, 0.5],
                    "extents_blender": [0.4, 0.4, 0.4],
                    "protected_bounds_blender": [[[-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]]],
                },
            )

        # 3. Valid box carve removes volume cleanly without leaving temp cutter object
        res_bc = bridge.execute_tool(
            "boolean_carve_region",
            {
                "object_name": "ShellA",
                "cutter_kind": "box",
                "center_blender": [0.0, 0.0, 0.5],
                "extents_blender": [0.4, 2.0, 0.4],
                "solver": "EXACT",
            },
        )
        assert "ShellA" in res_bc["affected_objects"]
        assert "_Forge3D_TempCutter" not in res_bc["stats"]["object_names"]

        # 4. fill_small_holes refuses to cap an intentional open cup
        from forge3d.refinement.fixtures import generate_validation_fixtures

        fix = generate_validation_fixtures(
            tmp_path / "fix",
            exe,
            names=["neg_intentional_open_shell", "neg_intentional_small_accessories", "synthetic_mesh_integrity"],
        )
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["neg_intentional_open_shell"] / "candidate.glb")})
        res_cup = bridge.execute_tool("fill_small_holes", {"require_predominantly_closed": True, "max_boundary_edge_ratio": 0.15})
        assert res_cup["loops_filled"] == 0

        # 5. recalculate_normals skips open thin shell safely
        res_nrm_skip = bridge.execute_tool("recalculate_normals", {"skip_open_thin_shells": True})
        assert len(res_nrm_skip["skipped_objects"]) >= 1

        # 6. remove_small_floaters_guarded preserves symmetric small studs
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["neg_intentional_small_accessories"] / "candidate.glb")})
        res_sym = bridge.execute_tool("remove_small_floaters_guarded", {"preserve_symmetric_pairs": True})
        assert res_sym["removed_component_count"] == 0

        # 7. synthetic_mesh_integrity exercises clean_degenerate, recalculate_normals, fill_small_holes & floater removal
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(fix["synthetic_mesh_integrity"] / "candidate.glb")})
        res_deg = bridge.execute_tool("clean_degenerate_geometry", {})
        assert res_deg["after_degenerate"] == 0
        res_nrm = bridge.execute_tool("recalculate_normals", {"skip_open_thin_shells": False})
        assert res_nrm["after_inconsistent_edges"] <= res_nrm["before_inconsistent_edges"]
        res_hole = bridge.execute_tool("fill_small_holes", {"max_sides": 16, "max_hole_area_ratio": 0.02})
        assert res_hole["loops_filled"] >= 1
        res_flt = bridge.execute_tool("remove_small_floaters_guarded", {"preserve_symmetric_pairs": True})
        assert res_flt["removed_component_count"] >= 1
        # Intentional companion must remain intact
        assert any("Companion" in nm for nm in res_flt["stats"]["object_names"])
    finally:
        bridge.disconnect(graceful=True)


@pytest.mark.blender
def test_transaction_auto_rollback_on_bad_repair_cancel_and_crash(tmp_path: Path) -> None:
    exe = _blender_exe()
    bridge = BlenderBridge()
    bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND)
    try:
        # Build clean cube GLB
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "Cube", "size": 1.0, "location": [0.0, 0.0, 0.5]})
        orig = tmp_path / "orig.glb"
        bridge.execute_tool("export_glb", {"path": str(orig)})
        orig_sha = compute_file_sha256(orig)
        orig_geo = inspect_mesh_geometry(orig)

        sb = WorkingCopySandbox(work_root=tmp_path / "work", run_id="rrun_rb", original_mesh_path=orig)
        cluster = DefectCluster(
            cluster_id="cls_1",
            defect_class="degenerate_triangles",
            evidence_tier=EvidenceTier.TIER_1_VERIFIED,
            evidence_quality=EvidenceQuality.MEASURED_EXACT,
            localization_class=LocalizationAccuracyClass.EXACT_INDICES,
        )

        # A) No-op repair (0 degenerates -> no improvement) must auto-rollback
        tx_noop = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=1,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=1,
            before_geo=orig_geo,
            original_geo=orig_geo,
            skip_post_render=True,
        )
        s1, v1 = tx_noop.execute()
        assert s1.tx_state == TransactionState.ROLLED_BACK
        assert s1.verdict == "rejected"
        assert v1 is not None and not v1.accepted
        assert compute_file_sha256(orig) == orig_sha

        # B) Pre-cancelled transaction must auto-rollback cleanly
        ev = threading.Event()
        ev.set()
        tx_cancel = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=2,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=2,
            before_geo=orig_geo,
            original_geo=orig_geo,
            cancel_event=ev,
            skip_post_render=True,
        )
        s2, _ = tx_cancel.execute()
        assert s2.tx_state == TransactionState.ROLLED_BACK
        assert s2.verdict == "cancelled"

        # C) Simulated Blender crash mid-transaction recovers & relaunches bridge cleanly
        def _kill_blender() -> None:
            bridge.emergency_stop()

        tx_crash = RepairTransaction(
            bridge=bridge,
            blender_executable=exe,
            sandbox=sb,
            run_id="rrun_rb",
            step_index=3,
            cluster=cluster,
            proposal=RepairProposal(
                cluster_id="cls_1",
                defect_class="degenerate_triangles",
                operation_name="clean_degenerate_geometry",
                risk_tier=OperationRiskTier.T0,
            ),
            attempt_number=3,
            before_geo=orig_geo,
            original_geo=orig_geo,
            inject_failure_fn=_kill_blender,
            skip_post_render=True,
        )
        s3, _ = tx_crash.execute()
        assert s3.tx_state == TransactionState.ROLLED_BACK
        assert s3.verdict == "error"
        assert bridge.is_connected
        assert compute_file_sha256(orig) == orig_sha
        assert compute_file_sha256(sb.accepted_glb_path) == orig_sha
    finally:
        bridge.disconnect(graceful=True)
