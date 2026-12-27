"""Tier 2 integration tests for isolated .venv-tex offline security and clean-project Godot 4.7.2 import."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r2_comparison_showcase
from forge3d.texturing.ai_adapters import DEFAULT_TEX_PYTHON, TextureWorkerClient

DRAKE_R1_GLB = Path(r"H:\Forge3D\Projects\Drake_C2_Master\exports\r1_v01\Drake_C2_70k_PBR_4K_r1_v01.glb")


@pytest.mark.skipif(not DEFAULT_TEX_PYTHON.exists(), reason=".venv-tex not installed")
def test_tex_worker_loopback_auth_and_strict_offline_guard() -> None:
    client = TextureWorkerClient(python_exe=DEFAULT_TEX_PYTHON, strict_offline=True)
    try:
        info = client.start()
        assert info["started"] is True
        env = client.call("env_info")
        assert env["strict_offline"] is True
        assert "2." in env["torch_version"]
        assert env["cuda_available"] is True

        # Outbound non-loopback network connection MUST be blocked!
        probe = client.call("test_offline_guard", {"host": "huggingface.co", "port": 443})
        assert probe["blocked"] is True
        assert "strict offline mode" in probe["detail"].lower()
    finally:
        client.stop()


@pytest.mark.blender
@pytest.mark.skipif(
    not GODOT_DEFAULT_EXE.exists() or not DRAKE_R1_GLB.exists(),
    reason="Godot 4.7.2 or Drake R1 GLB missing",
)
def test_clean_project_godot_r2_showcase_imports_zero_errors(tmp_path: Path) -> None:
    showcase_dir = tmp_path / "clean_r2_showcase"
    res = build_r2_comparison_showcase(
        showcase_dir,
        [{"label": "Candidate A", "file_stem": "Candidate_A", "glb_path": str(DRAKE_R1_GLB)}],
        GODOT_DEFAULT_EXE,
        auto_import=True,
    )
    ver = res["import_verification"]
    assert ver["ok"] is True, f"Clean Godot showcase import failed: {ver}"
    assert ver["errors"] == []
    assert ver["missing_imports"] == []
    assert ver["imported_scn_count"] >= 1
    assert ver["verify"]["mats_albedo"] >= 1
    assert ver["verify"]["mats_normal"] >= 1
    assert ver["verify"]["mats_roughness"] >= 1
    assert ver["verify"]["mats_metallic"] >= 1
    assert ver["verify"]["mats_ao"] >= 1
    # Verify blind isolation: no V0/V1/Marigold/MV-Adapter strings inside candidates.json
    cjson = (showcase_dir / "candidates.json").read_text(encoding="utf-8")
    for forbidden in ("V0", "V1", "V2", "V3", "V4", "Marigold", "MV-Adapter"):
        assert forbidden not in cjson
    if showcase_dir.exists():
        shutil.rmtree(showcase_dir, ignore_errors=True)
