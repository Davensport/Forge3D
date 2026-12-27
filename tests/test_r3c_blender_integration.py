"""Real Blender 5.2 integration test for R3-C reusable extremity reconstruction."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge3d.anatomy.extremity_landmarks import make_human_five_finger_digits
from forge3d.anatomy.extremity_schemas import ExtremityReconstructionPlan, ExtremitySpec
from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import AssetCategory, BlenderMode


@pytest.mark.blender
def test_reconstruct_extremities_synthetic_arm_exports_rig_and_actions(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not available")

    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        # Build a simple forearm stump cylinder GLB inside Blender
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool(
            "create_primitive",
            {"kind": "cylinder", "name": "Forearm", "size": 0.14, "location": [0.35, 0.0, 0.25]},
        )
        src_glb = tmp_path / "synthetic_arm.glb"
        bridge.execute_tool("export_glb", {"path": str(src_glb), "export_normals": True})

        plan = ExtremityReconstructionPlan(
            asset_name="SynthArm",
            asset_category=AssetCategory.CHARACTER,
            strategy_kind="human_five_finger",
            extremities=[
                ExtremitySpec(
                    kind="hand_left",
                    structure_type="human_five_finger",
                    side_sign=1.0,
                    boundary_center_bl=[0.35, 0.0, 0.18],
                    boundary_normal_bl=[0.0, 0.0, -1.0],
                    dorsal_axis_bl=[1.0, 0.0, 0.0],
                    lateral_axis_bl=[0.0, 1.0, 0.0],
                    wrist_radius_major=0.04,
                    wrist_radius_minor=0.03,
                    palm_length=0.085,
                    palm_width=0.085,
                    palm_thickness=0.032,
                    digit_base_length=0.095,
                    digits=make_human_five_finger_digits(1.0),
                )
            ],
        )
        out_b = tmp_path / "synth_hand.blend"
        out_g = tmp_path / "synth_hand.glb"
        res = bridge.execute_tool(
            "reconstruct_extremities",
            {
                "input_glb_path": str(src_glb),
                "plan_dict": plan.model_dump(mode="json"),
                "output_blend_path": str(out_b),
                "output_rigged_glb_path": str(out_g),
            },
            timeout=120.0,
        )
        assert not res.get("bypassed")
        assert out_b.exists() and out_g.exists()
        assert "Ext_04_Closed_Grip" in res["actions"]
        assert "Ext_05_Finger_Wave" in res["actions"]
        assert res["stitch_stats"]["hand_left"]["digit_count"] == 5
        assert res["movement_checks"]["body_max_disp_on_grip_m"] == 0.0
        assert res["movement_checks"]["first_extremity_grip_delta_m"] > 0.01
    finally:
        if hasattr(bridge, "process_manager"):
            bridge.process_manager.stop()
