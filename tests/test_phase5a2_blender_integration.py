"""Tier 2 Blender 5.2 + Godot 4.7.2 integration test for Phase 5A.2 tools."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke, verify_baked_glb_structural
from forge3d.texturing.projection import load_raw_f32_buffer


@pytest.mark.blender
def test_blender_5a2_depth_f32_packed_orm_and_godot_import(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed.")

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)

        # Create a simple UV-mapped cube & export as GLB
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "cube", "name": "TestCube", "size": 1.0})
        cube_glb = tmp_path / "cube.glb"
        bridge.execute_tool("export_glb", {"path": str(cube_glb), "export_normals": True})
        uv_glb = tmp_path / "cube_uv.glb"
        bridge.execute_tool("unwrap_proxy_smart_uv", {"proxy_glb_path": str(cube_glb), "output_glb_path": str(uv_glb), "resolution": 256, "padding_px": 4})

        # 1. render_projection_views -> exact float32 depth + silhouette + cameras.json
        p_out = bridge.execute_tool(
            "render_projection_views",
            {"glb_path": str(uv_glb), "output_dir": str(tmp_path / "proj"), "views": ["front", "back"], "resolution": 128},
            timeout=120.0,
        )
        dep = load_raw_f32_buffer(p_out["depth_f32_paths"]["front"], 128, 128, flip_y=True)
        assert dep.shape == (128, 128, 4)
        assert (dep[:, :, 3] > 0.5).any()
        assert float(dep[:, :, 0][dep[:, :, 3] > 0.5].min()) > 0.5

        # 2. export_textured_pbr_glb with shared packed ORM (R=AO, G=Rough, B=Metal)
        bc_p = tmp_path / "base_color.png"
        nm_p = tmp_path / "normal_tangent.png"
        orm_p = tmp_path / "orm.png"
        Image.fromarray(np.full((128, 128, 3), (48, 100, 180), dtype=np.uint8)).save(bc_p)
        Image.fromarray(np.full((128, 128, 3), (128, 128, 255), dtype=np.uint8)).save(nm_p)
        Image.fromarray(np.full((128, 128, 3), (235, 130, 220), dtype=np.uint8)).save(orm_p)

        out_glb = tmp_path / "cube_pbr.glb"
        bridge.execute_tool(
            "export_textured_pbr_glb",
            {
                "uv_proxy_glb_path": str(uv_glb),
                "output_glb_path": str(out_glb),
                "per_object_textures": {
                    "*": {"base_color": str(bc_p), "normal_tangent": str(nm_p), "orm": str(orm_p), "material_name": "Mat_TestPBR"}
                },
            },
            timeout=120.0,
        )
        st = verify_baked_glb_structural(out_glb)
        assert st["structural_glb_ok"] is True
        assert st["materials_with_albedo_texture"] == 1
        assert st["materials_with_normal_texture"] == 1
        assert st["materials_with_mr_texture"] == 1
        assert st["materials_with_occlusion_texture"] == 1
        assert st["materials_with_shared_packed_orm"] == 1

        # 3. render_texture_proof_views base_color_only + pbr_shaded
        pr = bridge.execute_tool(
            "render_texture_proof_views",
            {
                "glb_path": str(uv_glb),
                "output_dir": str(tmp_path / "renders"),
                "mode": "pbr_shaded",
                "lighting_env": "dramatic_rim",
                "views": ["front_left_3q"],
                "resolution": 256,
                "base_color_map_path": str(bc_p),
                "normal_map_path": str(nm_p),
                "orm_map_path": str(orm_p),
            },
            timeout=120.0,
        )
        assert Path(pr["renders"]["front_left_3q"]).exists()

        # 4. Real headless Godot 4.7.2 verification (if installed)
        godot_env = os.environ.get("FORGE3D_GODOT_EXE", r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")
        godot_exe = Path(godot_env) if godot_env else None
        if godot_exe and godot_exe.exists():
            gv = run_godot_headless_import_smoke(out_glb, godot_exe)
            assert gv.godot_engine_import_ok is True, f"Godot errors: {gv.godot_errors}"
            assert gv.imported_materials_with_albedo >= 1
            assert gv.imported_materials_with_normal >= 1
            assert gv.imported_materials_with_roughness >= 1
            assert gv.imported_materials_with_metallic >= 1
            assert gv.imported_materials_with_ao >= 1
            assert len(gv.godot_errors) == 0

        # 5. Phase 5A.2.1: adaptive_cage=True bake + calibrated neutral proof w/ swatches
        b_adapt = bridge.execute_tool(
            "bake_high_to_low_maps",
            {
                "high_glb_path": str(cube_glb),
                "low_uv_glb_path": str(uv_glb),
                "output_dir": str(tmp_path / "bake_adapt"),
                "resolution": 256,
                "padding_px": 4,
                "cage_extrusion_ratio": 0.004,
                "max_ray_distance_ratio": 0.02,
                "ao_samples": 4,
                "adaptive_cage": True,
            },
            timeout=120.0,
        )
        assert b_adapt["components"][0]["coverage_pct"] > 95.0
        pr_cal = bridge.execute_tool(
            "render_texture_proof_views",
            {
                "glb_path": str(uv_glb),
                "output_dir": str(tmp_path / "renders_cal"),
                "mode": "pbr_shaded",
                "lighting_env": "neutral_calibrated",
                "views": ["front"],
                "resolution": 256,
                "base_color_map_path": str(bc_p),
                "normal_map_path": str(nm_p),
                "orm_map_path": str(orm_p),
                "include_calibration_swatches": True,
            },
            timeout=120.0,
        )
        assert Path(pr_cal["renders"]["front"]).exists()
    finally:
        bridge.disconnect(graceful=True)
