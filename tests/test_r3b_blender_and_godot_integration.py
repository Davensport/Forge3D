"""Tier 2 Blender 5.2 & Godot 4.7.2 integration tests for Milestone R3-B."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.anatomy.eye_textures import generate_species_eye_textures
from forge3d.anatomy.pipeline import repair_working_mesh_safe
from forge3d.anatomy.schemas import EyeAnatomySpec, FacialAnatomyPlan, InternalAnatomySpec, JawMouthAnatomySpec, LocalHeadFrame
from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, verify_rigged_glb_in_godot_project


@pytest.mark.blender
def test_repair_small_unintended_boundaries_preserves_intentional_opening(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed.")

    # Build a closed icosphere, punch ONE small accidental hole on +X and ONE protected intentional hole on -X
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    fc = sphere.vertices[sphere.faces].mean(axis=1)
    # glTF Y-up (x, y, z) -> Blender Z-up (x, -z, y)
    acc_hole = (fc[:, 0] > 0.45) & (np.abs(fc[:, 1]) < 0.14) & (np.abs(fc[:, 2]) < 0.14)
    int_hole = (fc[:, 0] < -0.45) & (np.abs(fc[:, 1]) < 0.16) & (np.abs(fc[:, 2]) < 0.16)
    keep = ~(acc_hole | int_hole)
    holed = sphere.submesh([np.where(keep)[0]], append=True)
    in_glb = tmp_path / "holed.glb"
    out_glb = tmp_path / "repaired.glb"
    holed.export(str(in_glb), file_type="glb")

    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        rep = repair_working_mesh_safe(
            bridge,
            in_glb,
            out_glb,
            intentional_opening_boxes_bl=[{"min_bl": [-0.65, -0.25, -0.25], "max_bl": [-0.30, 0.25, 0.25]}],
            max_hole_span_ratio=0.35,
            max_loop_verts=100,
        )
    finally:
        bridge.disconnect(graceful=True)

    assert rep.repair_safe_ok is True
    assert rep.before_boundary_loops == 2
    assert rep.repaired_loop_count == 1
    assert rep.skipped_intentional_count == 1
    assert rep.after_boundary_loops == 1
    assert rep.after_non_manifold_edges == 0
    assert out_glb.exists()


@pytest.mark.blender
def test_reconstruct_facial_anatomy_synthetic_head_exports_rig_and_actions(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed.")

    # Synthetic oval head in glTF Y-up
    head = trimesh.creation.icosphere(subdivisions=4, radius=0.22)
    head.vertices[:, 1] *= 1.18
    head.vertices[:, 2] *= 1.10
    head_glb = tmp_path / "syn_head.glb"
    head.export(str(head_glb), file_type="glb")

    frame = LocalHeadFrame(
        origin_bl=[0.0, 0.0, 0.0],
        bounds_min_bl=[-0.22, -0.24, -0.26],
        bounds_max_bl=[0.22, 0.24, 0.26],
        head_width=0.44,
        head_height=0.52,
        head_depth=0.48,
        scale_norm=0.83,
        vertex_count=len(head.vertices),
        source="auto_detected",
    )
    eye_spec = EyeAnatomySpec(
        species_preset="creature_round",
        left_center_bl=[0.08, -0.20, 0.06],
        right_center_bl=[-0.08, -0.20, 0.06],
        eyeball_radius=0.025,
        orbital_yaw_outward_deg=22.0,
        gaze_yaw_outward_deg=10.0,
        source="manual_config",
    )
    jaw_spec = JawMouthAnatomySpec(
        enabled=True,
        jaw_hinge_bl=[0.0, 0.02, -0.04],
        mouth_seam_points_yz=[[-0.26, -0.07], [-0.14, -0.06], [-0.04, -0.04]],
        mouth_corner_y=-0.04,
        mouth_width_profile=[[-0.26, 0.06], [-0.14, 0.14], [-0.04, 0.18]],
        oral_cavity_height_m=0.055,
        oral_cavity_width_m=0.14,
        throat_depth_m=0.06,
        throat_blend_z_min=-0.22,
        source="manual_config",
    )
    int_spec = InternalAnatomySpec(enabled=True, upper_tooth_count=8, lower_tooth_count=8, tooth_length_m=0.016, source="inferred")
    plan = FacialAnatomyPlan(
        asset_name="SynHead",
        asset_category=AssetCategory.CREATURE,
        strategy_kind="creature_reptilian_facial",
        head_frame=frame,
        eye_spec=eye_spec,
        jaw_spec=jaw_spec,
        internal_spec=int_spec,
    )
    eye_tex = generate_species_eye_textures(eye_spec, tmp_path / "eye_tex", texture_size=128)
    out_blend = tmp_path / "syn_rig.blend"
    out_glb = tmp_path / "syn_rig.glb"

    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        res = bridge.execute_tool(
            "reconstruct_facial_anatomy",
            {
                "input_glb_path": str(head_glb),
                "plan_dict": plan.model_dump(mode="json"),
                "eye_texture_paths": eye_tex,
                "output_blend_path": str(out_blend),
                "output_rigged_glb_path": str(out_glb),
            },
            timeout=300.0,
        )
    finally:
        bridge.disconnect(graceful=True)

    assert out_blend.exists() and out_glb.exists()
    assert "Jaw" in res["bones"] and "Eye_L" in res["bones"] and "Tongue_Tip" in res["bones"]
    assert "08_Mouth_Roar" in res["actions"] and "10_Combined_Demo" in res["actions"]
    assert res["movement_checks"]["upper_lid_drop_on_full_blink_m"] > 0.005
    assert res["movement_checks"]["lower_teeth_drop_on_roar_m"] > 0.015
    assert res["movement_checks"]["upper_teeth_drift_on_roar_m"] < 0.0001


@pytest.mark.blender
def test_godot_showcase_r3b_rig_and_animations_import_cleanly() -> None:
    showcase_dir = Path(r"H:\Forge3D\GodotShowcase_R3B")
    if not showcase_dir.exists() or not GODOT_DEFAULT_EXE.exists():
        pytest.skip("GodotShowcase_R3B or Godot 4.7.2 not available.")
    ver = verify_rigged_glb_in_godot_project(showcase_dir, GODOT_DEFAULT_EXE)
    assert ver["ok"] is True, f"Godot rigged verify failed: {ver}"
    assert ver["errors"] == []
    assert ver["skeleton_count"] >= 1
    assert ver["bone_count"] >= 10
    assert ver["animation_count"] >= 10
    assert any("Jaw" in b for b in ver["bone_names"])
    assert any("Eye_L" in b for b in ver["bone_names"])
    assert any("08_Mouth_Roar" in a for a in ver["animation_names"])
    assert any("10_Combined_Demo" in a for a in ver["animation_names"])
