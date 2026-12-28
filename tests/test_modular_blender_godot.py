"""Tier 2 real Blender 5.2 + Godot 4.7.2 integration tests for modular reconstruction."""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.components.library import ComponentLibraryManager
from forge3d.components.schemas import ArticulationSpec, LibraryComponentMetadata
from forge3d.components.spatial_validator import validate_modular_assembly
from forge3d.core.models import BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, import_and_verify_godot_project
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


@pytest.mark.blender
def test_blender_modular_cart_and_library_wheel_reuse_and_godot(tmp_path: Path) -> None:
    if not BLENDER_EXE.exists():
        pytest.skip("Blender 5.2 not installed.")

    src = tmp_path / "dummy_cart.glb"
    box = trimesh.creation.box(extents=[1.58, 1.09, 1.99])
    box.export(str(src))

    out_glb = tmp_path / "cart_modular.glb"
    out_blend = tmp_path / "cart_modular.blend"
    sec_glb = tmp_path / "secondary_truck.glb"

    br = BlenderBridge()
    try:
        br.launch_and_connect(BLENDER_EXE, BlenderMode.BACKGROUND)
        res = br.execute_tool(
            "reconstruct_wheeled_assembly",
            {
                "source_glb_path": str(src),
                "output_glb_path": str(out_glb),
                "output_blend_path": str(out_blend),
                "asset_name": "TestCart",
                "reconstruction_profile": "draft_primitive",
                "candidates": [
                    {
                        "candidate_key": "wheel_left",
                        "extra_params": {"radius": 0.40, "width": 0.085, "spoke_count": 8, "center_x": 0.64, "axle_y": 0.37, "axle_z": -0.14},
                    },
                    {"candidate_key": "cargo_body", "extra_params": {"body_cut_x": 0.55}},
                ],
            },
            timeout=120.0,
        )
        assert out_glb.exists() and out_blend.exists()
        assert Path(res["wheel_standalone_glb"]).exists()
        assert res["wheel_to_body_clearance"] > 0.0
        assert res["instanced_wheel_pair"] is True

        val = validate_modular_assembly(out_glb)
        assert val["ok"] is True
        assert val["instanced_mesh_count"] >= 1
        assert len(val["wheel_checks"]) == 2
        assert all(w["passed"] for w in val["wheel_checks"])

        # Exploded preview check
        exp_glb = tmp_path / "cart_exploded.glb"
        br.execute_tool(
            "export_exploded_or_posed_preview",
            {"input_glb_path": str(out_glb), "output_glb_path": str(exp_glb), "explode_factor": 0.8},
            timeout=120.0,
        )
        assert exp_glb.exists() and exp_glb.stat().st_size > 1024

        # Reuse saved wheel in isolated secondary assembly via ComponentLibrary (zero AI!)
        lib = ComponentLibraryManager(tmp_path / "lib")
        saved = lib.save_component(
            res["wheel_standalone_glb"],
            LibraryComponentMetadata(
                name="Test Spoked Wheel",
                role_tag="wheel",
                articulation=ArticulationSpec(articulation_type="rotational_axle", wheel_radius=0.4),
            ),
        )
        res_sec = br.execute_tool(
            "build_reused_wheel_secondary_assembly",
            {
                "wheel_glb_path": str(lib.resolve_mesh_path(saved.entry_id)),
                "output_glb_path": str(sec_glb),
                "asset_name": "HandTruck",
                "wheel_scale": 0.82,
            },
            timeout=120.0,
        )
        assert sec_glb.exists()
        assert res_sec["mesh_object_count"] == 4
        assert lib.verify_entry_integrity(saved.entry_id)

        # Godot 4.7.2 headless import smoke (skip if Godot absent)
        if GODOT_DEFAULT_EXE.exists():
            gs = run_godot_headless_import_smoke(out_glb, GODOT_DEFAULT_EXE)
            assert gs.godot_engine_import_ok is True
            assert len(gs.godot_errors) == 0
    finally:
        br.disconnect(graceful=True)


@pytest.mark.blender
def test_blender_modular_workbench_and_weapon(tmp_path: Path) -> None:
    if not BLENDER_EXE.exists():
        pytest.skip("Blender 5.2 not installed.")

    src = tmp_path / "dummy.glb"
    trimesh.creation.box(extents=[1.0, 1.0, 1.0]).export(str(src))
    wb_glb = tmp_path / "workbench_modular.glb"
    sw_glb = tmp_path / "sword_modular.glb"

    br = BlenderBridge()
    try:
        br.launch_and_connect(BLENDER_EXE, BlenderMode.BACKGROUND)
        res_wb = br.execute_tool(
            "reconstruct_workbench_assembly",
            {"source_glb_path": str(src), "output_glb_path": str(wb_glb), "asset_name": "Bench", "reconstruction_profile": "draft_primitive"},
            timeout=120.0,
        )
        assert wb_glb.exists()
        assert res_wb["mesh_object_count"] >= 11
        val_wb = validate_modular_assembly(wb_glb)
        assert val_wb["ok"] is True
        assert len(val_wb["drawer_checks"]) == 2

        res_sw = br.execute_tool(
            "reconstruct_weapon_assembly",
            {"source_glb_path": str(src), "output_glb_path": str(sw_glb), "asset_name": "Sword", "reconstruction_profile": "draft_primitive"},
            timeout=120.0,
        )
        assert sw_glb.exists()
        assert res_sw["mesh_object_count"] == 5
        assert res_sw["socket_count"] == 1
        val_sw = validate_modular_assembly(sw_glb)
        assert val_sw["ok"] is True
        assert "Socket_equipment_grip" in val_sw["socket_names"]
    finally:
        br.disconnect(graceful=True)


@pytest.mark.blender
def test_blender_stale_gltf_node_group_purge_regression() -> None:
    """Ensure importing a textured GLB never crashes on stale legacy glTF Settings node groups."""
    import subprocess
    import tempfile

    cart_glb = Path(r"H:\Forge3D\Projects\Medieval Cart V3\exports\Medieval_Cart_V3_wf_20261227_163716.glb")
    if not BLENDER_EXE.exists() or not cart_glb.exists():
        pytest.skip("Blender 5.2 or baseline Cart GLB not available.")

    script = f"""
import sys, bpy
sys.path.insert(0, r"D:\\Forge3D\\blender_addon")
from forge3d_bridge import geometry_ops
geometry_ops.reset_scene()
ng = bpy.data.node_groups.new("glTF Settings", "ShaderNodeTree")
ng.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
res = geometry_ops.import_model(r"{cart_glb}")
imgs = [im.name for im in bpy.data.images if im.size[0] >= 1024]
assert res["stats"]["triangle_count"] >= 50000
assert len(imgs) >= 3, f"Expected >=3 packed hi-res images, got {{imgs}}"
print("PURGE_REGRESSION_OK", len(imgs), res["stats"]["triangle_count"])
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        sp = Path(fh.name)
    try:
        r = subprocess.run([str(BLENDER_EXE), "--background", "--factory-startup", "--python", str(sp)], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-600:]
        assert "PURGE_REGRESSION_OK" in r.stdout, r.stdout[-600:]
    finally:
        sp.unlink(missing_ok=True)
