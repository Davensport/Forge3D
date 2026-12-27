"""Tier 2 integration test verifying clean-project Godot 4.7.2 R2-B showcase import."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r2b_comparison_showcase

DRAKE_V1_GLB = Path(r"H:\Forge3D\Projects\Drake_C2_Master\exports\r1_v01\Drake_C2_70k_PBR_4K_r1_v01.glb")
DRAKE_V3_GLB = Path(r"H:\Forge3D\Projects\Drake_C2_Master\exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V3.glb")
DRAKE_V5_GLB = Path(r"H:\Forge3D\Projects\Drake_C2_Master\exports\r2b_v01\Drake_C2_70k_PBR_4K_r2b_V5.glb")


@pytest.mark.blender
@pytest.mark.skipif(
    not GODOT_DEFAULT_EXE.exists() or not DRAKE_V1_GLB.exists() or not DRAKE_V3_GLB.exists() or not DRAKE_V5_GLB.exists(),
    reason="Godot 4.7.2 or Drake V1/V3/V5 GLBs missing",
)
def test_clean_project_godot_r2b_showcase_imports_v1_v3_v5(tmp_path: Path) -> None:
    showcase_dir = tmp_path / "clean_r2b_showcase"
    res = build_r2b_comparison_showcase(
        showcase_dir,
        [
            {"label": "V1 — R1 Ref Projection", "file_stem": "V1_R1_RefProjection", "glb_path": str(DRAKE_V1_GLB)},
            {"label": "V3 — MV-Adapter Base", "file_stem": "V3_MVAdapter_Base", "glb_path": str(DRAKE_V3_GLB)},
            {"label": "V5 — AI-First Regional Fusion", "file_stem": "V5_Regional_Fusion", "glb_path": str(DRAKE_V5_GLB)},
        ],
        GODOT_DEFAULT_EXE,
        auto_import=True,
    )
    ver = res["import_verification"]
    assert ver["ok"] is True, f"Clean R2-B Godot showcase import failed: {ver}"
    assert ver["errors"] == []
    assert ver["missing_imports"] == []
    assert ver["imported_scn_count"] == 3
    for key in ("mats_albedo", "mats_normal", "mats_roughness", "mats_metallic", "mats_ao"):
        assert ver["verify"][key] >= 1
    assert (showcase_dir / "Launch_R2B_Showcase.bat").exists()
    assert (showcase_dir / "Launch_R2B_Showcase.ps1").exists()
    if showcase_dir.exists():
        shutil.rmtree(showcase_dir, ignore_errors=True)
