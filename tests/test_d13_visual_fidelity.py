"""Unit tests for D13 Fidelity-First Hybrid mode & master stone/rope swatch extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from forge3d.components.fidelity_texturing import extract_master_material_swatches
from forge3d.pipeline.asset_workflow import AssetWorkflowConfig
from forge3d.tools.registry import build_default_tool_registry


def test_extract_master_material_swatches_captures_stone_and_rope(tmp_path: Path) -> None:
    # Build a synthetic GLB with distinct weathered mossy stone + warm golden rope patches
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    # Stone patch (mid-gray with subtle cool blue-green tint != default [0.38,0.37,0.35])
    img[:, :128, :] = [138, 146, 152]
    # Rope patch (warm golden-tan != default [0.56,0.44,0.28])
    img[:, 128:, :] = [196, 156, 92]

    m = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    uv = np.zeros((len(m.vertices), 2), dtype=np.float32)
    uv[::2, 0] = 0.25
    uv[1::2, 0] = 0.75
    uv[:, 1] = 0.5
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(img))
    glb = tmp_path / "textured_master.glb"
    m.export(str(glb))

    sw = extract_master_material_swatches(glb)
    assert sw["has_master_texture"] is True
    assert any("stone_from_master_px=" in s for s in sw["source_notes"])
    assert any("rope_from_master_px=" in s for s in sw["source_notes"])
    # Ensure extracted values moved clearly away from hardcoded defaults
    assert abs(sw["stone_rgb"][0] - 0.38) > 0.08
    assert abs(sw["rope_rgb"][0] - 0.56) > 0.12


def test_universal_reconstruct_tool_defaults_to_fidelity_first_hybrid() -> None:
    reg = build_default_tool_registry()
    validated = reg.validate_call(
        "reconstruct_universal_component_assembly",
        {
            "source_glb_path": "a.glb",
            "output_glb_path": "b.glb",
            "asset_name": "Neutral",
            "universal_components": [{"key": "base", "name": "Base", "role_tag": "base", "capability_family": "hollow_container"}],
        },
    )
    assert validated["reconstruction_mode"] == "fidelity_first_hybrid"

    proc = reg.validate_call(
        "reconstruct_universal_component_assembly",
        {
            "source_glb_path": "a.glb",
            "output_glb_path": "b.glb",
            "asset_name": "Neutral",
            "reconstruction_mode": "procedural_precision",
            "universal_components": [{"key": "base", "name": "Base", "role_tag": "base", "capability_family": "hollow_container"}],
        },
    )
    assert proc["reconstruction_mode"] == "procedural_precision"


def test_workflow_config_defaults_to_fidelity_first_hybrid() -> None:
    cfg = AssetWorkflowConfig(asset_name="NeutralAsset")
    assert cfg.universal_reconstruction_mode == "fidelity_first_hybrid"
