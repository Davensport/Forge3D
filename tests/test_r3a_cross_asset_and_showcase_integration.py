"""Tier 2 integration tests for R3-A cross-asset universality & clean GodotShowcase_R3A import."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r3a_geometry_showcase

DRAKE_70K_GLB = Path(r"H:\Forge3D\Projects\Drake_C2_Master\textures\phase5a1_v01\uv_4k\drake_70k_uv.glb")
SCOUT_ASM_GLB = Path(r"H:\Forge3D\Projects\Scout_Human_Master\assemblies\asm_ee2733675f4e_assembled_master.glb")
CHEST_BOX_GLB = Path(r"H:\Forge3D\Projects\Treasure_Chest_Modular_Master\assemblies\chest_lower_box.glb")


@pytest.mark.blender
@pytest.mark.skipif(
    not SCOUT_ASM_GLB.exists() or not CHEST_BOX_GLB.exists(),
    reason="Permanent Scout Human or Treasure Chest master missing",
)
def test_r3a_cross_asset_organic_and_hard_surface_extraction() -> None:
    """Verify real Blender 5.2 regional extraction & selective cache invalidation on Scout + Chest."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_r3a_cross_asset_validation",
        r"d:\Forge3D\scripts\run_r3a_cross_asset_validation.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rep = mod.run_cross_asset_validation(render_proofs=False)
    assert rep["immutable_hashes_intact"] is True
    assert rep["scout_human_organic"]["extracted_faces"] > 5000
    assert rep["scout_human_organic"]["cache_invalidation_scope"] == "merged_assembly"
    assert rep["scout_human_organic"]["stage_key_changed_on_replace"] is True
    assert rep["treasure_chest_hard_surface"]["extracted_faces"] > 100
    assert rep["treasure_chest_hard_surface"]["cache_invalidation_scope"] == "component_isolated"
    assert rep["treasure_chest_hard_surface"]["lid_cache_key_preserved_bit_exact"] is True
    assert rep["treasure_chest_hard_surface"]["lock_cache_key_invalidated"] is True


@pytest.mark.blender
@pytest.mark.skipif(
    not GODOT_DEFAULT_EXE.exists() or not DRAKE_70K_GLB.exists(),
    reason="Godot 4.7.2 or Drake 70k proxy missing",
)
def test_clean_project_godot_r3a_clay_showcase_imports_zero_errors(tmp_path: Path) -> None:
    showcase_dir = tmp_path / "clean_r3a_showcase"
    res = build_r3a_geometry_showcase(
        showcase_dir,
        [{"label": "1 — Existing 70k Proxy", "file_stem": "Existing_70k_Proxy", "glb_path": str(DRAKE_70K_GLB)}],
        GODOT_DEFAULT_EXE,
        auto_import=True,
    )
    ver = res["import_verification"]
    assert ver["ok"] is True, f"Clean R3-A Godot showcase import failed: {ver}"
    assert ver["errors"] == []
    assert ver["missing_imports"] == []
    assert ver["imported_scn_count"] == 1
    assert (showcase_dir / "Launch_R3A_Showcase.bat").exists()
    assert (showcase_dir / "Launch_R3A_Showcase.ps1").exists()
    if showcase_dir.exists():
        shutil.rmtree(showcase_dir, ignore_errors=True)
