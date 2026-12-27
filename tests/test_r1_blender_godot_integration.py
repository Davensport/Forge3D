"""Tier 2 Blender 5.2 + Godot 4.7.2 integration tests for R1 fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.texturing.godot_smoke import render_godot_pbr_screenshots, run_godot_headless_import_smoke

pytestmark = pytest.mark.blender
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")


@pytest.fixture(scope="module")
def blender_bridge():
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not installed")
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        yield bridge
    finally:
        bridge.disconnect(graceful=True)


def test_depth_aware_occluder_mask_does_not_mask_back_wall(blender_bridge: BlenderBridge, tmp_path: Path) -> None:
    """Prove Front_Attachment occluder masks front wall ONLY and NEVER punches a hole on back wall."""
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    # Small attachment mounted flush on the front face (glTF +Z = Blender -Y!)
    att = trimesh.creation.box(extents=[0.28, 0.28, 0.14])
    att.apply_translation([0.0, 0.0, 0.54])

    sc = trimesh.Scene()
    sc.geometry["HostBox"] = box
    sc.geometry["Front_Lock"] = att
    sc.graph.update(frame_to="HostBox", frame_from=sc.graph.base_frame, geometry="HostBox")
    sc.graph.update(frame_to="Front_Lock", frame_from=sc.graph.base_frame, geometry="Front_Lock")
    glb = tmp_path / "chest_synth.glb"
    sc.export(str(glb), file_type="glb")

    out_dir = tmp_path / "proj"
    blender_bridge.execute_tool(
        "render_projection_views",
        {
            "glb_path": str(glb),
            "output_dir": str(out_dir),
            "views": ["front", "back"],
            "resolution": 256,
            "occluder_objects": ["Front_Lock"],
        },
        timeout=120.0,
    )
    with Image.open(out_dir / "occluder_mask_front.png") as im_f:
        front_pct = float(np.mean(np.asarray(im_f.convert("RGB"))[:, :, 0] > 127))
    with Image.open(out_dir / "occluder_mask_back.png") as im_b:
        back_pct = float(np.mean(np.asarray(im_b.convert("RGB"))[:, :, 0] > 127))

    assert front_pct > 0.02, f"Expected front occluder mask to cover lock, got {front_pct}"
    assert back_pct == 0.0, f"Depth-aware occluder MUST NOT mask back wall! Got {back_pct}"


def test_export_normal_strength_and_godot_agx_parity(blender_bridge: BlenderBridge, tmp_path: Path) -> None:
    """Export textured cube with stylized normal_strength=0.72 and verify Blender+Godot AgX smoke."""
    if not GODOT_EXE.exists():
        pytest.skip("Godot 4.7.2 console binary not found")

    cube = trimesh.creation.box(extents=[0.8, 0.8, 0.8])
    # Assign simple UV coords so glTF exporter keeps TEXCOORD_0
    uvs = np.zeros((len(cube.vertices), 2), dtype=np.float32)
    uvs[:, 0] = (cube.vertices[:, 0] + 0.4) / 0.8
    uvs[:, 1] = (cube.vertices[:, 1] + 0.4) / 0.8
    cube.visual = trimesh.visual.TextureVisuals(uv=uvs)
    src_glb = tmp_path / "cube_uv.glb"
    cube.export(str(src_glb), file_type="glb")

    bc = tmp_path / "bc.png"
    nrm = tmp_path / "nrm.png"
    orm = tmp_path / "orm.png"
    Image.fromarray(np.full((128, 128, 3), (170, 120, 82), dtype=np.uint8)).save(bc)
    Image.fromarray(np.full((128, 128, 3), (128, 128, 255), dtype=np.uint8)).save(nrm)
    Image.fromarray(np.full((128, 128, 3), (220, 185, 0), dtype=np.uint8)).save(orm)

    out_glb = tmp_path / "cube_pbr_r1.glb"
    blender_bridge.execute_tool(
        "export_textured_pbr_glb",
        {
            "uv_proxy_glb_path": str(src_glb),
            "output_glb_path": str(out_glb),
            "per_object_textures": {
                "*": {
                    "base_color": str(bc),
                    "normal_tangent": str(nrm),
                    "orm": str(orm),
                    "normal_strength": 0.72,
                    "material_name": "Mat_R1_Test",
                }
            },
        },
        timeout=120.0,
    )
    gv = run_godot_headless_import_smoke(out_glb, GODOT_EXE)
    assert gv.godot_engine_import_ok is True
    assert gv.imported_materials_with_albedo == 1
    assert gv.imported_materials_with_normal == 1
    assert gv.imported_materials_with_ao == 1
    shots = render_godot_pbr_screenshots(
        out_glb, GODOT_EXE, tmp_path / "gd_shots",
        views=[{"name": "front"}], resolution=256,
        neutral_calibrated=True, include_calibration_swatches=True,
    )
    assert shots["ok"] is True
    assert len(shots["errors"]) == 0
