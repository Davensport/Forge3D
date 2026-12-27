"""Tier 1 unit tests for Milestone R3-B universal facial anatomy & safe repair infrastructure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from forge3d.anatomy.eye_textures import (
    erase_painted_eyes_from_albedo,
    generate_species_eye_textures,
)
from forge3d.anatomy.landmarks import select_anatomy_strategy
from forge3d.anatomy.schemas import (
    EyeAnatomySpec,
    LocalHeadFrame,
    ProtectedRegionBox,
)
from forge3d.core.models import AssetCategory
from forge3d.tools.registry import build_default_tool_registry


def test_strategy_routing_bypasses_non_biological_categories() -> None:
    non_bio = [
        AssetCategory.PROP,
        AssetCategory.WEAPON_EQUIPMENT,
        AssetCategory.ARCHITECTURE,
        AssetCategory.FURNITURE_PROP,
        AssetCategory.VEHICLE_MECHANICAL,
        AssetCategory.VEGETATION,
        AssetCategory.APPAREL_ARMOR,
        AssetCategory.ENVIRONMENT,
        AssetCategory.PRECISION,
    ]
    for cat in non_bio:
        strat, reason = select_anatomy_strategy(cat, role_tag="main")
        assert strat == "none_bypass", f"Expected bypass for {cat}"
        assert "bypassed" in reason.lower()

    assert select_anatomy_strategy(AssetCategory.CUSTOM, role_tag="chest")[0] == "none_bypass"
    assert select_anatomy_strategy(AssetCategory.CHARACTER, role_tag="head")[0] == "human_facial"
    assert select_anatomy_strategy(AssetCategory.CREATURE, role_tag="head", species_hint="reptilian")[0] == "creature_reptilian_facial"
    assert select_anatomy_strategy(AssetCategory.ORGANIC, role_tag="head", species_hint="generic")[0] == "generic_organic_facial"


def test_local_head_frame_normalization_round_trip() -> None:
    frame = LocalHeadFrame(
        origin_bl=[0.02, -0.45, 0.78],
        bounds_min_bl=[-0.30, -0.85, 0.55],
        bounds_max_bl=[0.34, -0.05, 1.15],
        head_width=0.64,
        head_height=0.60,
        head_depth=0.80,
        scale_norm=1.18,
        vertex_count=1000,
        source="auto_detected",
    )
    pt = [0.10, -0.65, 0.85]
    n_pt = frame.world_to_local_norm(pt)
    rec = frame.local_norm_to_world(n_pt)
    for a, b in zip(pt, rec):
        assert abs(a - b) < 1e-4


def test_species_eye_textures_reptilian_dark_sclera_vs_human(tmp_path: Path) -> None:
    rep_spec = EyeAnatomySpec(
        species_preset="reptilian_slit",
        left_center_bl=[0.1, -0.6, 0.8],
        right_center_bl=[-0.1, -0.6, 0.8],
        eyeball_radius=0.025,
        iris_rgb=[240, 134, 22],
        iris_outer_rgb=[150, 40, 8],
        sclera_rgb=[28, 18, 14],
        pupil_shape="vertical_slit",
        iris_radius_frac=0.72,
    )
    rep_tex = generate_species_eye_textures(rep_spec, tmp_path / "rep", texture_size=256)
    with Image.open(rep_tex["base_color"]) as im:
        arr = np.asarray(im.convert("RGB"))
    # Rear sclera corner MUST stay dark (never white bug-eye sclera!)
    assert float(arr[8, 8].mean()) < 45.0
    # Center pupil MUST be dark vertical slit
    assert float(arr[128, 128].mean()) < 30.0
    # ORM green (roughness) low/glossy, red (AO) = 255 unoccluded
    with Image.open(rep_tex["orm"]) as im_o:
        orm = np.asarray(im_o.convert("RGB"))
    assert int(orm[128, 128, 0]) == 255
    assert int(orm[128, 128, 1]) < 35

    hum_spec = EyeAnatomySpec(
        species_preset="human_realistic",
        left_center_bl=[0.036, -0.1, 0.86],
        right_center_bl=[-0.036, -0.1, 0.86],
        eyeball_radius=0.013,
        iris_rgb=[86, 118, 138],
        iris_outer_rgb=[42, 58, 70],
        sclera_rgb=[228, 220, 214],
        pupil_shape="round",
        iris_radius_frac=0.44,
    )
    hum_tex = generate_species_eye_textures(hum_spec, tmp_path / "hum", texture_size=256)
    with Image.open(hum_tex["base_color"]) as im_h:
        arr_h = np.asarray(im_h.convert("RGB"))
    # Human sclera at outer mid-equator is bright warm off-white
    assert float(arr_h[128, 220].mean()) > 100.0


def test_erase_painted_eyes_only_touches_orbital_3d_neighborhood(tmp_path: Path) -> None:
    sz = 64
    rgb = np.full((sz, sz, 3), (62, 74, 88), dtype=np.uint8)
    # Paint fake orange eye at pixel (20, 20)
    rgb[18:23, 18:23] = (245, 135, 20)
    # Paint unrelated gold buckle accent far away at pixel (50, 50)
    rgb[48:53, 48:53] = (245, 195, 40)
    in_png = tmp_path / "albedo.png"
    out_png = tmp_path / "albedo_clean.png"
    Image.fromarray(rgb).save(in_png)

    pos_ws = np.full((sz, sz, 3), (0.0, 0.0, 0.0), dtype=np.float32)
    pos_ws[15:26, 15:26] = np.array([0.10, -0.68, 0.82], dtype=np.float32)
    pos_ws[45:56, 45:56] = np.array([0.18, -0.25, 0.10], dtype=np.float32)
    isl_mask = np.ones((sz, sz), dtype=bool)

    spec = EyeAnatomySpec(
        left_center_bl=[0.10, -0.68, 0.82],
        right_center_bl=[-0.10, -0.68, 0.82],
        eyeball_radius=0.025,
    )
    res = erase_painted_eyes_from_albedo(in_png, pos_ws, isl_mask, spec, out_png)
    assert res["erased_pixels"] > 20
    with Image.open(out_png) as im_out:
        out_arr = np.asarray(im_out.convert("RGB"))
    # Orange eye removed (red channel dropped dramatically)
    assert int(out_arr[20, 20, 0]) < 120
    # Unrelated gold buckle untouched bit-exactly
    assert tuple(out_arr[50, 50].tolist()) == (245, 195, 40)


def test_r3b_tool_registry_schemas() -> None:
    reg = build_default_tool_registry()
    for name in (
        "repair_small_unintended_boundaries",
        "reconstruct_facial_anatomy",
        "bake_v5_textures_onto_r3b_skin",
        "apply_transferred_textures_to_blend",
        "render_facial_anatomy_poses",
    ):
        t = reg.get(name)
        assert t is not None, f"Missing tool {name}"
        assert t.implemented_in_phase1 is True
        assert t.phase_target == "R3-B"
    # Verify ProtectedRegionBox schema accepts canonical fields
    box = ProtectedRegionBox(label="horn", min_bl=[-1, -1, 1], max_bl=[1, 1, 2], source="manual_config")
    assert box.source == "manual_config"


def test_windows_showcase_launcher_ascii_escaping_and_spaces(tmp_path: Path) -> None:
    import os
    import subprocess
    from forge3d.evaluation.godot_showcase import write_windows_showcase_launcher

    proj_dir = tmp_path / "Forge3D Showcase With Spaces"
    proj_dir.mkdir(parents=True)
    # Create a pre-imported stub so mock launcher runs launch path cleanly
    (proj_dir / ".godot" / "imported").mkdir(parents=True)
    (proj_dir / "assets").mkdir(parents=True)

    hostile_title = 'Forge3D R3-B — Anatomy & Movement • "Test" $env:USERPROFILE'
    mock_godot = proj_dir / "mock godot.bat"
    log_file = proj_dir / "mock_args.log"
    mock_godot.write_text(f'@echo off\r\necho %* > "{log_file}"\r\nexit /b 0\r\n', encoding="ascii")

    res = write_windows_showcase_launcher(
        proj_dir,
        mock_godot,
        base_name="Launch_Test_Showcase",
        title=hostile_title,
    )
    bat_path = Path(res["bat"])
    ps1_path = Path(res["ps1"])

    # Strict 7-bit ASCII (zero UTF-8 mojibake bytes)
    bat_raw = bat_path.read_bytes()
    ps1_raw = ps1_path.read_bytes()
    assert all(b < 128 for b in bat_raw)
    assert all(b < 128 for b in ps1_raw)
    assert b"title Forge3D R3-B - Anatomy ^& Movement" in bat_raw
    assert b"\r\n" in bat_raw and b"\r\n" in ps1_raw

    # Zero PowerShell 5.1 AST parser errors
    parse_cmd = (
        "$errs = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}', [ref]$null, [ref]$errs); "
        "if ($errs -and $errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 2 }"
    )
    p_chk = subprocess.run(["powershell.exe", "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True)
    assert p_chk.returncode == 0, f"PS1 parser error: {p_chk.stderr}\n{p_chk.stdout}"

    # Execute actual PS1 through Windows PowerShell 5.1
    env = dict(os.environ)
    env["GODOT_EXE"] = str(mock_godot)
    p_ps1 = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_ps1.returncode == 0, f"PS1 exec failed: {p_ps1.stderr}\n{p_ps1.stdout}"
    assert "not allowed" not in p_ps1.stderr.lower()
    assert str(proj_dir) in log_file.read_text(encoding="ascii")

    # Execute actual BAT through cmd.exe
    log_file.unlink()
    p_bat = subprocess.run(
        ["cmd.exe", "/c", str(bat_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_bat.returncode == 0, f"BAT exec failed: {p_bat.stderr}\n{p_bat.stdout}"
    assert "is not recognized" not in p_bat.stderr.lower()
    assert str(proj_dir) in log_file.read_text(encoding="ascii")
