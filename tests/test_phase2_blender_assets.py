"""Real headless Blender 5.2 tests for non-destructive AI import and asymmetric 4-view reference rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode


@pytest.mark.blender
def test_asymmetric_test_asset_and_non_destructive_import(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    assert installs, "Blender 5.2 installation required."

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(installs[0].executable, mode=BlenderMode.BACKGROUND, startup_timeout=30.0)

        # 1. Build asymmetric procedural totem & render 4 orthographic transparent RGBA references
        created = bridge.execute_tool("create_asymmetric_test_asset", {})
        assert created["created"] is True
        assert created["stats"]["object_count"] == 5

        ref_dir = tmp_path / "asym_refs"
        rendered = bridge.execute_tool("render_orthographic_references", {"output_dir": str(ref_dir), "resolution": 512})
        views = rendered["views"]
        assert set(views.keys()) == {"front", "back", "left", "right"}

        arrays: dict[str, np.ndarray] = {}
        for k, p in views.items():
            path = Path(p)
            assert path.exists() and path.stat().st_size > 2000
            arr = np.array(Image.open(path))
            assert arr.shape == (512, 512, 4)
            # Ensure real transparent background + visible subject
            assert float(np.mean(arr[..., 3] < 20)) > 0.20
            assert float(np.mean(arr[..., 3] > 200)) > 0.05
            arrays[k] = arr

        # Confirm left (+X green cannon arm) and right (-X amber shield) are genuinely distinct views
        diff_lr = float(np.mean(np.abs(arrays["left"].astype(np.float32) - arrays["right"].astype(np.float32))))
        assert diff_lr > 5.0, f"Left and right views unexpectedly identical (diff={diff_lr})"

        # 2. Verify non-destructive import preserves existing scene objects & adds clay material
        existing_count = bridge.execute_tool("inspect_mesh")["object_count"]
        gen_glb = tmp_path / "fake_gen.glb"
        trimesh.creation.icosphere(subdivisions=2, radius=0.35).export(str(gen_glb))

        imp = bridge.execute_tool(
            "import_generated_asset",
            {"path": str(gen_glb), "collection_name": "Forge3D_Generated", "assign_clay_material": True},
        )
        assert imp["collection"] == "Forge3D_Generated"
        assert imp["stats"]["object_count"] == existing_count + 1
        assert "Mat_Forge3D_StudioClay" in imp["stats"]["material_names"]
    finally:
        bridge.disconnect(graceful=True)
        assert bridge.owned_pid is None
