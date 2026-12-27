"""Godot 4.x showcase import verification, Windows launcher generation, and R2 blind comparison builder.

Fixes the R1 standalone showcase launch bug:
  `ERROR: No loader found for resource: res://assets/*.glb`
caused by writing project.godot + showcase.tscn + copying raw .glb files without running
`godot --headless --path <dir> --import --quit` first.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

GODOT_DEFAULT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

_VERIFY_SHOWCASE_GD = r"""extends SceneTree

func _init():
	var packed = ResourceLoader.load("res://showcase.tscn")
	if packed == null:
		print("FORGE3D_SHOWCASE_VERIFY:" + JSON.stringify({"ok": false, "error": "Failed to load res://showcase.tscn"}))
		quit(2)
		return
	var root = packed.instantiate()
	var meshes = 0
	var mats_total = 0
	var mats_albedo = 0
	var mats_normal = 0
	var mats_roughness = 0
	var mats_metallic = 0
	var mats_ao = 0
	var stack = [root]
	while stack.size() > 0:
		var nd = stack.pop_back()
		if nd is MeshInstance3D:
			var mi = nd as MeshInstance3D
			if mi.mesh != null:
				meshes += 1
				for si in range(mi.mesh.get_surface_count()):
					var mat = mi.mesh.surface_get_material(si)
					if mat is BaseMaterial3D:
						mats_total += 1
						if mat.albedo_texture != null:
							mats_albedo += 1
						if mat.normal_enabled and mat.normal_texture != null:
							mats_normal += 1
						if mat.roughness_texture != null:
							mats_roughness += 1
						if mat.metallic_texture != null:
							mats_metallic += 1
						if mat.ao_enabled and mat.ao_texture != null:
							mats_ao += 1
		for ch in nd.get_children():
			stack.append(ch)
	root.free()
	var out = {
		"ok": meshes > 0,
		"meshes": meshes,
		"mats_total": mats_total,
		"mats_albedo": mats_albedo,
		"mats_normal": mats_normal,
		"mats_roughness": mats_roughness,
		"mats_metallic": mats_metallic,
		"mats_ao": mats_ao,
	}
	print("FORGE3D_SHOWCASE_VERIFY:" + JSON.stringify(out))
	quit(0)
"""


def import_and_verify_godot_project(
    project_dir: str | Path,
    godot_exe: str | Path,
    expected_glb_relpaths: list[str] | None = None,
    *,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run headless Godot import on a showcase dir and verify showcase.tscn loads with zero errors."""
    t0 = time.perf_counter()
    pdir = Path(project_dir).resolve()
    gexe = Path(godot_exe).resolve()
    if not gexe.exists():
        return {"ok": False, "error": f"Godot executable not found: {gexe}", "import_ran": False}

    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    imp = subprocess.run(
        [str(gexe), "--headless", "--path", str(pdir), "--import", "--quit"],
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=cflags,
    )

    missing_imports: list[str] = []
    for rel in expected_glb_relpaths or []:
        imp_file = pdir / (rel + ".import")
        if not imp_file.exists():
            missing_imports.append(rel)

    verify_script = pdir / "_verify_showcase.gd"
    verify_payload: dict[str, Any] = {}
    errors: list[str] = []
    chk_rc = -1
    try:
        verify_script.write_text(_VERIFY_SHOWCASE_GD, encoding="utf-8")
        chk = subprocess.run(
            [str(gexe), "--headless", "--path", str(pdir), "--script", "res://_verify_showcase.gd", "--quit"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cflags,
        )
        chk_rc = chk.returncode
        for ln in (imp.stdout + "\n" + imp.stderr + "\n" + chk.stdout + "\n" + chk.stderr).splitlines():
            ls = ln.strip()
            if ls.startswith("ERROR:") or ls.startswith("SCRIPT ERROR:") or "No loader found" in ls:
                errors.append(ls)
            if ls.startswith("FORGE3D_SHOWCASE_VERIFY:"):
                verify_payload = json.loads(ls.split("FORGE3D_SHOWCASE_VERIFY:", 1)[1])
    finally:
        if verify_script.exists():
            try:
                verify_script.unlink()
            except OSError:
                pass
        uid_file = pdir / "_verify_showcase.gd.uid"
        if uid_file.exists():
            try:
                uid_file.unlink()
            except OSError:
                pass

    imported_dir = pdir / ".godot" / "imported"
    scn_files = list(imported_dir.glob("*.scn")) if imported_dir.exists() else []
    ok = (
        imp.returncode == 0
        and chk_rc == 0
        and not missing_imports
        and bool(verify_payload.get("ok"))
        and len(errors) == 0
        and len(scn_files) >= len(expected_glb_relpaths or [])
    )
    return {
        "ok": ok,
        "import_ran": True,
        "import_rc": imp.returncode,
        "verify_rc": chk_rc,
        "imported_scn_count": len(scn_files),
        "missing_imports": missing_imports,
        "verify": verify_payload,
        "errors": errors,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def _sanitize_ascii_launcher_text(text: str) -> str:
    """Normalize punctuation and strip non-ASCII characters so BAT/PS1 files never suffer mojibake."""
    replacements = {
        "\u2014": "-",  # em dash
        "\u2013": "-",  # en dash
        "\u2212": "-",  # minus sign
        "\u2022": "-",  # bullet
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00d7": "x",
        "\u00b0": " deg",
        "\u2192": "->",
        "\r": " ",
        "\n": " ",
        "\t": " ",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    out = "".join(ch for ch in out if 32 <= ord(ch) <= 126)
    return " ".join(out.split())


def _escape_cmd_title(text: str) -> str:
    """Escape cmd.exe metacharacters for a bare `title ...` statement."""
    safe = _sanitize_ascii_launcher_text(text)
    for ch, esc in (("^", "^^"), ("&", "^&"), ("|", "^|"), ("<", "^<"), (">", "^>"), ("%", "%%")):
        safe = safe.replace(ch, esc)
    return safe


def _ps_single_quote(text: str) -> str:
    """Format a literal single-quoted PowerShell string (immune to $, &, quotes, spaces)."""
    return "'" + str(text).replace("'", "''") + "'"


def write_windows_showcase_launcher(
    project_dir: str | Path,
    godot_exe: str | Path,
    base_name: str = "Launch_Showcase",
    title: str = "Forge3D Godot Showcase",
) -> dict[str, str]:
    """Write strict-ASCII, space- and metacharacter-safe Windows .bat + .ps1 auto-import launchers."""
    pdir = Path(project_dir).resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    gexe_str = str(Path(godot_exe))

    safe_title = _sanitize_ascii_launcher_text(title)
    cmd_title = _escape_cmd_title(safe_title)
    ps_title = _ps_single_quote(safe_title)
    ps_default_godot = _ps_single_quote(gexe_str)
    safe_base = _sanitize_ascii_launcher_text(base_name).replace(" ", "_")

    ps1_path = pdir / f"{safe_base}.ps1"
    bat_path = pdir / f"{safe_base}.bat"

    ps1_lines = [
        f"# {safe_title} - Auto-Import & Interactive Launcher",
        '$ErrorActionPreference = "Stop"',
        "$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path",
        f"$Title = {ps_title}",
        f"$DefaultGodot = {ps_default_godot}",
        "",
        "function Resolve-GodotExe {",
        "    if ($env:GODOT_EXE -and (Test-Path -LiteralPath $env:GODOT_EXE)) { return $env:GODOT_EXE }",
        "    if (Test-Path -LiteralPath $DefaultGodot) { return $DefaultGodot }",
        "    $cmd = Get-Command godot, godot4, Godot_v4.7.2-stable_win64_console.exe -ErrorAction SilentlyContinue | Select-Object -First 1",
        "    if ($cmd) { return $cmd.Source }",
        '    throw "Godot 4.7.2 executable not found. Set GODOT_EXE or place it at: $DefaultGodot"',
        "}",
        "",
        "$GodotExe = Resolve-GodotExe",
        '$ImportedDir = Join-Path $ProjectDir ".godot\\imported"',
        '$AssetsDir = Join-Path $ProjectDir "assets"',
        "",
        "$NeedImport = -not (Test-Path -LiteralPath $ImportedDir)",
        "if (-not $NeedImport -and (Test-Path -LiteralPath $AssetsDir)) {",
        '    $Glbs = @(Get-ChildItem -LiteralPath $AssetsDir -Filter "*.glb" -File -ErrorAction SilentlyContinue)',
        "    foreach ($g in $Glbs) {",
        '        $imp = $g.FullName + ".import"',
        "        if (-not (Test-Path -LiteralPath $imp)) {",
        "            $NeedImport = $true",
        "            break",
        "        }",
        "    }",
        '    $Scns = @(Get-ChildItem -LiteralPath $ImportedDir -Filter "*.scn" -File -ErrorAction SilentlyContinue)',
        "    if ($Glbs.Count -gt 0 -and $Scns.Count -lt $Glbs.Count) {",
        "        $NeedImport = $true",
        "    }",
        "}",
        "",
        "if ($NeedImport) {",
        '    Write-Host "[Forge3D] Importing GLB assets into Godot cache before launch..." -ForegroundColor Cyan',
        '    & $GodotExe --headless --path "$ProjectDir" --import --quit',
        "    if ($LASTEXITCODE -ne 0) {",
        '        throw "Godot headless import failed (exit $LASTEXITCODE)."',
        "    }",
        '    Write-Host "[Forge3D] Import complete." -ForegroundColor Green',
        "} else {",
        '    Write-Host "[Forge3D] Godot import cache is ready." -ForegroundColor Green',
        "}",
        "",
        'Write-Host ("[Forge3D] Launching " + $Title + "...") -ForegroundColor Cyan',
        '& $GodotExe --path "$ProjectDir" @args',
        "exit $LASTEXITCODE",
        "",
    ]
    bat_lines = [
        "@echo off",
        "setlocal",
        f"title {cmd_title}",
        f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0{safe_base}.ps1" %*',
        "set \"EXIT_CODE=%ERRORLEVEL%\"",
        "if not \"%EXIT_CODE%\"==\"0\" pause",
        "exit /b %EXIT_CODE%",
        "",
    ]
    ps1_bytes = "\r\n".join(ps1_lines).encode("ascii")
    bat_bytes = "\r\n".join(bat_lines).encode("ascii")
    ps1_path.write_bytes(ps1_bytes)
    bat_path.write_bytes(bat_bytes)
    return {"bat": str(bat_path), "ps1": str(ps1_path)}


def build_r2_comparison_showcase(
    showcase_dir: str | Path,
    blind_candidates: list[dict[str, str]],
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    *,
    title: str = "Forge3D R2-A Drake Blind Texture Comparison",
    auto_import: bool = True,
) -> dict[str, Any]:
    """Build standalone interactive Godot 4.7.2 R2 comparison showcase (blind by default).

    `blind_candidates`: ordered list of dicts with keys:
      - `label`: e.g. `"Candidate A"`
      - `file_stem`: e.g. `"Candidate_A"`
      - `glb_path`: absolute path to exported GLB
    No V0-V4 or technology names are written into the showcase directory so blind review stays pure.
    """
    sdir = Path(showcase_dir).resolve()
    assets_dir = sdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale candidate GLBs from prior runs so omitted/failed candidates never linger
    for old_f in assets_dir.glob("Candidate_*.glb*"):
        try:
            old_f.unlink()
        except OSError:
            pass

    copied_relpaths: list[str] = []
    manifest_items: list[dict[str, str]] = []
    ext_res_lines: list[str] = []
    node_lines: list[str] = []

    for idx, entry in enumerate(blind_candidates):
        lbl = str(entry["label"])
        stem = str(entry["file_stem"])
        src = Path(entry["glb_path"]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Candidate GLB missing for showcase: {src}")
        dst = assets_dir / f"{stem}.glb"
        shutil.copy2(src, dst)
        rel = f"assets/{stem}.glb"
        copied_relpaths.append(rel)
        res_id = f"{idx + 2}_cand_{stem.lower()}"
        ext_res_lines.append(f'[ext_resource type="PackedScene" path="res://{rel}" id="{res_id}"]')
        vis = "true" if idx == 0 else "false"
        node_lines.append(
            f'[node name="{stem}" parent="Candidates" instance=ExtResource("{res_id}")]\n'
            f"visible = {vis}\n"
        )
        manifest_items.append({"label": lbl, "node_name": stem})

    (sdir / "candidates.json").write_text(
        json.dumps({"blind_mode_default": True, "candidates": manifest_items}, indent=2),
        encoding="utf-8",
    )

    (sdir / "project.godot").write_text(
        "[application]\n"
        f'config/name="{title}"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7", "Forward Plus")\n'
        "[display]\n"
        "window/size/viewport_width=1440\n"
        "window/size/viewport_height=880\n",
        encoding="utf-8",
    )

    load_steps = 8 + len(blind_candidates)
    tscn_text = (
        f"[gd_scene load_steps={load_steps} format=3]\n\n"
        '[ext_resource type="Script" path="res://r2_showcase.gd" id="1_ctrl"]\n'
        + "\n".join(ext_res_lines)
        + """

[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_studio"]
sky_top_color = Color(0.42, 0.44, 0.48, 1)
sky_horizon_color = Color(0.52, 0.54, 0.58, 1)
ground_bottom_color = Color(0.24, 0.26, 0.29, 1)
ground_horizon_color = Color(0.34, 0.36, 0.40, 1)
sky_energy_multiplier = 0.82
ground_energy_multiplier = 0.72

[sub_resource type="Sky" id="Sky_studio"]
sky_material = SubResource("ProceduralSkyMaterial_studio")

[sub_resource type="Environment" id="Environment_studio"]
background_mode = 1
background_color = Color(0.227, 0.243, 0.275, 1)
sky = SubResource("Sky_studio")
ambient_light_source = 3
ambient_light_sky_contribution = 1.0
ambient_light_energy = 0.48
reflected_light_source = 2
tonemap_mode = 4
tonemap_exposure = 0.76

[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.18, 0.19, 0.22, 1)
roughness = 0.90
metallic = 0.0

[sub_resource type="PlaneMesh" id="PlaneMesh_floor"]
material = SubResource("StandardMaterial3D_floor")
size = Vector2(36, 36)

[node name="Forge3D_Showcase_R2" type="Node3D"]
script = ExtResource("1_ctrl")

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_studio")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-34, 32, 0)
light_color = Color(1, 0.99, 0.98, 1)
light_energy = 0.92
shadow_enabled = true

[node name="FillLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-28, -45, 0)
light_color = Color(0.96, 0.98, 1, 1)
light_energy = 0.40

[node name="RimLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-26, 152, 0)
light_color = Color(0.99, 0.99, 1, 1)
light_energy = 0.34

[node name="StudioFloor" type="MeshInstance3D" parent="."]
mesh = SubResource("PlaneMesh_floor")

[node name="Candidates" type="Node3D" parent="."]
"""
        + "\n".join(node_lines)
        + """
[node name="CalibrationSpheres" type="Node3D" parent="."]
visible = false

[node name="Camera3D" type="Camera3D" parent="."]
fov = 34.0
near = 0.03
far = 120.0

[node name="HUD" type="CanvasLayer" parent="."]

[node name="ActiveBadge" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 14.0
offset_right = 760.0
offset_bottom = 52.0
theme_override_colors/font_color = Color(0.98, 0.96, 0.88, 1)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.85)
theme_override_font_sizes/font_size = 24
text = "Candidate A"

[node name="ControlsLabel" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 52.0
offset_right = 1260.0
offset_bottom = 104.0
theme_override_colors/font_color = Color(0.90, 0.93, 0.98, 0.92)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.78)
theme_override_font_sizes/font_size = 14
text = "Drag: Orbit  •  Middle/Shift+Drag: Pan  •  Scroll: Zoom  •  [1-5 / Left / Right] Switch Candidate (camera preserved!)
[F] Front  [B] Back  [Q] Left  [E] Right  [H] Face Close-Up  [A] Armor Close-Up  [G] Gameplay  [R] Reset  •  [L] Studio/Outdoor  •  [J/K] Light Yaw  •  [C] Swatches"
"""
    )
    (sdir / "showcase.tscn").write_text(tscn_text, encoding="utf-8")

    gd_script = r"""extends Node3D

@onready var cam: Camera3D = $Camera3D
@onready var we: WorldEnvironment = $WorldEnvironment
@onready var key_light: DirectionalLight3D = $KeyLight
@onready var fill_light: DirectionalLight3D = $FillLight
@onready var rim_light: DirectionalLight3D = $RimLight
@onready var cands_root: Node3D = $Candidates
@onready var spheres_root: Node3D = $CalibrationSpheres
@onready var active_badge: Label = $HUD/ActiveBadge
@onready var floor_mesh: MeshInstance3D = $StudioFloor

var candidates: Array = []
var active_idx: int = 0
var outdoor_mode: bool = false
var key_yaw_deg: float = 32.0

var asset_center: Vector3 = Vector3(0.0, 1.0, 0.0)
var asset_extent: float = 2.0

var yaw: float = 0.42
var pitch: float = 0.22
var distance: float = 4.1
var target: Vector3 = Vector3(0.0, 1.0, 0.0)
var goal_yaw: float = 0.42
var goal_pitch: float = 0.22
var goal_distance: float = 4.1
var goal_target: Vector3 = Vector3(0.0, 1.0, 0.0)
var _orbiting: bool = false
var _panning: bool = false

func _ready() -> void:
	var f := FileAccess.open("res://candidates.json", FileAccess.READ)
	var meta: Dictionary = JSON.parse_string(f.get_as_text())
	f.close()
	var items: Array = meta.get("candidates", [])
	for item in items:
		var nd := cands_root.get_node_or_null(str(item["node_name"])) as Node3D
		if nd != null:
			candidates.append({"label": str(item["label"]), "node": nd})

	# Compute combined rest-pose AABB from first candidate & ground cleanly on Y=0
	if candidates.size() > 0:
		var aabb := _compute_aabb(candidates[0]["node"])
		var y_shift := -aabb.position.y
		for c in candidates:
			c["node"].position.y += y_shift
		floor_mesh.position.y = 0.0
		asset_center = Vector3(aabb.position.x + aabb.size.x * 0.5, aabb.size.y * 0.5, aabb.position.z + aabb.size.z * 0.5)
		asset_extent = maxf(aabb.size.x, maxf(aabb.size.y, aabb.size.z))
		target = asset_center
		goal_target = asset_center
		distance = asset_extent * 2.05
		goal_distance = distance
		_build_calibration_spheres()

	_select_candidate(0)
	_apply_lighting()
	_apply_camera()

func _compute_aabb(root: Node3D) -> AABB:
	var first := true
	var out := AABB()
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh != null:
				var ba := mi.global_transform * mi.mesh.get_aabb()
				if first:
					out = ba
					first = false
				else:
					out = out.merge(ba)
		for ch in nd.get_children():
			stk.append(ch)
	return out

func _build_calibration_spheres() -> void:
	var r := asset_extent * 0.042
	var specs := [
		[Color(0.04, 0.04, 0.04), 0.0, 0.85],
		[Color(0.18, 0.18, 0.18), 0.0, 0.85],
		[Color(0.90, 0.90, 0.90), 0.0, 0.85],
		[Color(0.90, 0.90, 0.90), 1.0, 0.15],
	]
	for si in range(specs.size()):
		var sp := MeshInstance3D.new()
		var sm := SphereMesh.new()
		sm.radius = r
		sm.height = r * 2.0
		var mat := StandardMaterial3D.new()
		mat.albedo_color = specs[si][0]
		mat.metallic = specs[si][1]
		mat.roughness = specs[si][2]
		sm.material = mat
		sp.mesh = sm
		sp.position = Vector3(asset_extent * 0.36 + si * r * 2.4, r, asset_extent * 0.25)
		spheres_root.add_child(sp)

func _select_candidate(idx: int) -> void:
	if candidates.is_empty():
		return
	active_idx = posmod(idx, candidates.size())
	for i in range(candidates.size()):
		candidates[i]["node"].visible = (i == active_idx)
	_update_hud()

func _update_hud() -> void:
	if candidates.is_empty():
		active_badge.text = "No Candidates Loaded"
		return
	var env_txt := "Outdoor Daylight" if outdoor_mode else "Neutral Studio (AgX + Sky IBL)"
	var sw_txt := "  •  Swatches: ON" if spheres_root.visible else ""
	active_badge.text = "%s  (%d / %d)  —  %s%s  •  Key Yaw: %d°" % [
		candidates[active_idx]["label"],
		active_idx + 1,
		candidates.size(),
		env_txt,
		sw_txt,
		int(round(key_yaw_deg)),
	]

func _apply_lighting() -> void:
	var env := we.environment
	var sky_mat := env.sky.sky_material as ProceduralSkyMaterial
	if outdoor_mode:
		env.background_mode = Environment.BG_SKY
		sky_mat.sky_top_color = Color(0.24, 0.45, 0.78, 1.0)
		sky_mat.sky_horizon_color = Color(0.76, 0.84, 0.94, 1.0)
		sky_mat.ground_horizon_color = Color(0.46, 0.44, 0.39, 1.0)
		sky_mat.ground_bottom_color = Color(0.22, 0.21, 0.18, 1.0)
		sky_mat.sky_energy_multiplier = 1.05
		sky_mat.ground_energy_multiplier = 0.80
		env.ambient_light_energy = 0.62
		env.tonemap_exposure = 0.88
		key_light.light_color = Color(1.0, 0.96, 0.88, 1.0)
		key_light.light_energy = 1.55
		key_light.rotation_degrees = Vector3(-42.0, key_yaw_deg, 0.0)
		fill_light.light_color = Color(0.78, 0.88, 1.0, 1.0)
		fill_light.light_energy = 0.28
		rim_light.light_energy = 0.22
	else:
		env.background_mode = Environment.BG_COLOR
		env.background_color = Color(0.227, 0.243, 0.275, 1.0)
		sky_mat.sky_top_color = Color(0.42, 0.44, 0.48, 1.0)
		sky_mat.sky_horizon_color = Color(0.52, 0.54, 0.58, 1.0)
		sky_mat.ground_horizon_color = Color(0.34, 0.36, 0.40, 1.0)
		sky_mat.ground_bottom_color = Color(0.24, 0.26, 0.29, 1.0)
		sky_mat.sky_energy_multiplier = 0.82
		sky_mat.ground_energy_multiplier = 0.72
		env.ambient_light_energy = 0.48
		env.tonemap_exposure = 0.76
		key_light.light_color = Color(1.0, 0.99, 0.98, 1.0)
		key_light.light_energy = 0.92
		key_light.rotation_degrees = Vector3(-34.0, key_yaw_deg, 0.0)
		fill_light.light_color = Color(0.96, 0.98, 1.0, 1.0)
		fill_light.light_energy = 0.40
		rim_light.light_energy = 0.34
	_update_hud()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if Input.is_key_pressed(KEY_SHIFT):
				_panning = mb.pressed
				_orbiting = false
			else:
				_orbiting = mb.pressed
				_panning = false
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			_orbiting = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_panning = mb.pressed
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			goal_distance = clampf(goal_distance * 0.88, 0.25, 20.0)
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			goal_distance = clampf(goal_distance * 1.14, 0.25, 20.0)
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _orbiting:
			goal_yaw -= mm.relative.x * 0.0065
			goal_pitch = clampf(goal_pitch + mm.relative.y * 0.0055, -0.45, 1.42)
		elif _panning:
			var right := cam.global_transform.basis.x
			var up := cam.global_transform.basis.y
			var sc := goal_distance * 0.0014
			goal_target -= right * mm.relative.x * sc
			goal_target += up * mm.relative.y * sc
	elif event is InputEventKey:
		var ke := event as InputEventKey
		if ke.pressed and not ke.echo:
			match ke.keycode:
				KEY_1: _select_candidate(0)
				KEY_2: _select_candidate(1)
				KEY_3: _select_candidate(2)
				KEY_4: _select_candidate(3)
				KEY_5: _select_candidate(4)
				KEY_LEFT: _select_candidate(active_idx - 1)
				KEY_RIGHT: _select_candidate(active_idx + 1)
				KEY_F:
					goal_target = asset_center; goal_distance = asset_extent * 2.05; goal_yaw = 0.0; goal_pitch = 0.06
				KEY_B:
					goal_target = asset_center; goal_distance = asset_extent * 2.05; goal_yaw = PI; goal_pitch = 0.08
				KEY_Q:
					goal_target = asset_center; goal_distance = asset_extent * 2.05; goal_yaw = PI * 0.5; goal_pitch = 0.06
				KEY_E:
					goal_target = asset_center; goal_distance = asset_extent * 2.05; goal_yaw = -PI * 0.5; goal_pitch = 0.06
				KEY_H:
					goal_target = asset_center + Vector3(0.0, asset_extent * 0.36, asset_extent * 0.25); goal_distance = asset_extent * 0.55; goal_yaw = 0.14; goal_pitch = 0.06
				KEY_A:
					goal_target = asset_center + Vector3(asset_extent * 0.14, asset_extent * 0.15, asset_extent * 0.08); goal_distance = asset_extent * 0.65; goal_yaw = 0.65; goal_pitch = 0.14
				KEY_G:
					goal_target = asset_center; goal_distance = asset_extent * 3.8; goal_yaw = 0.52; goal_pitch = 0.34
				KEY_R:
					goal_target = asset_center; goal_distance = asset_extent * 2.05; goal_yaw = 0.42; goal_pitch = 0.22
				KEY_L:
					outdoor_mode = not outdoor_mode
					_apply_lighting()
				KEY_C:
					spheres_root.visible = not spheres_root.visible
					_update_hud()

func _process(delta: float) -> void:
	var light_changed := false
	if Input.is_key_pressed(KEY_J):
		key_yaw_deg -= 42.0 * delta
		light_changed = true
	if Input.is_key_pressed(KEY_K):
		key_yaw_deg += 42.0 * delta
		light_changed = true
	if light_changed:
		key_yaw_deg = fposmod(key_yaw_deg + 180.0, 360.0) - 180.0
		_apply_lighting()

	var k := minf(1.0, delta * 10.0)
	yaw = lerpf(yaw, goal_yaw, k)
	pitch = lerpf(pitch, goal_pitch, k)
	distance = lerpf(distance, goal_distance, k)
	target = target.lerp(goal_target, k)
	_apply_camera()

func _apply_camera() -> void:
	var cp := cos(pitch)
	var offset := Vector3(sin(yaw) * cp * distance, sin(pitch) * distance, cos(yaw) * cp * distance)
	cam.look_at_from_position(target + offset, target, Vector3.UP)
"""
    (sdir / "r2_showcase.gd").write_text(gd_script, encoding="utf-8")

    launchers = write_windows_showcase_launcher(
        sdir,
        godot_exe,
        base_name="Launch_R2_Showcase",
        title=title,
    )

    import_info: dict[str, Any] = {"ok": False, "import_ran": False}
    if auto_import:
        import_info = import_and_verify_godot_project(sdir, godot_exe, copied_relpaths)

    return {
        "showcase_dir": str(sdir),
        "candidates": manifest_items,
        "launchers": launchers,
        "import_verification": import_info,
    }


def build_r2b_comparison_showcase(
    showcase_dir: str | Path,
    variants: list[dict[str, str]],
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    *,
    title: str = "Forge3D R2-B — V1 / V3 / V5 Regional Texture Fusion Comparison",
    auto_import: bool = True,
) -> dict[str, Any]:
    """Build standalone interactive Godot 4.7.2 R2-B labeled comparison showcase with auto-import.

    `variants`: ordered list of dicts with keys:
      - `label`: e.g. `"V1 — R1 Ref Projection"`
      - `file_stem`: e.g. `"V1_R1_RefProjection"`
      - `glb_path`: absolute path to exported GLB
    Preserves camera position, rotation, zoom, lighting preset, and key light yaw across switches.
    """
    sdir = Path(showcase_dir).resolve()
    assets_dir = sdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    for old_f in assets_dir.glob("*.glb*"):
        try:
            old_f.unlink()
        except OSError:
            pass

    copied_relpaths: list[str] = []
    manifest_items: list[dict[str, str]] = []
    ext_res_lines: list[str] = []
    node_lines: list[str] = []

    for idx, entry in enumerate(variants):
        lbl = str(entry["label"])
        stem = str(entry["file_stem"])
        src = Path(entry["glb_path"]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Variant GLB missing for R2-B showcase: {src}")
        dst = assets_dir / f"{stem}.glb"
        shutil.copy2(src, dst)
        rel = f"assets/{stem}.glb"
        copied_relpaths.append(rel)
        res_id = f"{idx + 2}_var_{stem.lower()}"
        ext_res_lines.append(f'[ext_resource type="PackedScene" path="res://{rel}" id="{res_id}"]')
        vis = "true" if idx == 0 else "false"
        node_lines.append(
            f'[node name="{stem}" parent="Candidates" instance=ExtResource("{res_id}")]\n'
            f"visible = {vis}\n"
        )
        manifest_items.append({"label": lbl, "node_name": stem})

    (sdir / "candidates.json").write_text(
        json.dumps({"blind_mode_default": False, "candidates": manifest_items}, indent=2),
        encoding="utf-8",
    )
    (sdir / "project.godot").write_text(
        "[application]\n"
        f'config/name="{title}"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7", "Forward Plus")\n'
        "[display]\n"
        "window/size/viewport_width=1440\n"
        "window/size/viewport_height=880\n",
        encoding="utf-8",
    )

    load_steps = 8 + len(variants)
    tscn_text = (
        f"[gd_scene load_steps={load_steps} format=3]\n\n"
        '[ext_resource type="Script" path="res://r2b_showcase.gd" id="1_ctrl"]\n'
        + "\n".join(ext_res_lines)
        + """

[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_studio"]
sky_top_color = Color(0.42, 0.44, 0.48, 1)
sky_horizon_color = Color(0.52, 0.54, 0.58, 1)
ground_bottom_color = Color(0.24, 0.26, 0.29, 1)
ground_horizon_color = Color(0.34, 0.36, 0.40, 1)
sky_energy_multiplier = 0.82
ground_energy_multiplier = 0.72

[sub_resource type="Sky" id="Sky_studio"]
sky_material = SubResource("ProceduralSkyMaterial_studio")

[sub_resource type="Environment" id="Environment_studio"]
background_mode = 1
background_color = Color(0.227, 0.243, 0.275, 1)
sky = SubResource("Sky_studio")
ambient_light_source = 3
ambient_light_sky_contribution = 1.0
ambient_light_energy = 0.48
reflected_light_source = 2
tonemap_mode = 4
tonemap_exposure = 0.76

[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.18, 0.19, 0.22, 1)
roughness = 0.90
metallic = 0.0

[sub_resource type="PlaneMesh" id="PlaneMesh_floor"]
material = SubResource("StandardMaterial3D_floor")
size = Vector2(36, 36)

[node name="Forge3D_Showcase_R2B" type="Node3D"]
script = ExtResource("1_ctrl")

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_studio")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-34, 32, 0)
light_color = Color(1, 0.99, 0.98, 1)
light_energy = 0.92
shadow_enabled = true

[node name="FillLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-28, -45, 0)
light_color = Color(0.96, 0.98, 1, 1)
light_energy = 0.40

[node name="RimLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-26, 152, 0)
light_color = Color(0.99, 0.99, 1, 1)
light_energy = 0.34

[node name="StudioFloor" type="MeshInstance3D" parent="."]
mesh = SubResource("PlaneMesh_floor")

[node name="Candidates" type="Node3D" parent="."]
"""
        + "\n".join(node_lines)
        + """
[node name="CalibrationSpheres" type="Node3D" parent="."]
visible = false

[node name="Camera3D" type="Camera3D" parent="."]
fov = 34.0
near = 0.03
far = 120.0

[node name="HUD" type="CanvasLayer" parent="."]

[node name="ActiveBadge" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 14.0
offset_right = 1120.0
offset_bottom = 52.0
theme_override_colors/font_color = Color(0.98, 0.96, 0.88, 1)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.85)
theme_override_font_sizes/font_size = 22
text = "V1 — R1 Ref Projection"

[node name="ControlsLabel" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 52.0
offset_right = 1320.0
offset_bottom = 104.0
theme_override_colors/font_color = Color(0.90, 0.93, 0.98, 0.92)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.78)
theme_override_font_sizes/font_size = 14
text = "Drag: Orbit  •  Middle/Shift+Drag: Pan  •  Scroll: Zoom  •  [1] V1  [2] V3  [3] V5  [Left/Right] Cycle (camera & light preserved!)
[F] Front  [B] Back  [Q] Left  [E] Right  [H] Face/Eyes  [A] Armor  [G] Gameplay  [R] Reset  •  [L] Studio/Outdoor  •  [J/K] Light Yaw  •  [C] Swatches"
"""
    )
    (sdir / "showcase.tscn").write_text(tscn_text, encoding="utf-8")

    # Reuse the verified R2 interactive camera/lighting controller verbatim
    r2_gd = Path(r"H:\Forge3D\GodotShowcase_R2\r2_showcase.gd")
    if r2_gd.exists():
        gd_script = r2_gd.read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(f"Missing reference controller script: {r2_gd}")
    (sdir / "r2b_showcase.gd").write_text(gd_script, encoding="utf-8")

    launchers = write_windows_showcase_launcher(
        sdir,
        godot_exe,
        base_name="Launch_R2B_Showcase",
        title=title,
    )
    import_info: dict[str, Any] = {"ok": False, "import_ran": False}
    if auto_import:
        import_info = import_and_verify_godot_project(sdir, godot_exe, copied_relpaths)

    return {
        "showcase_dir": str(sdir),
        "variants": manifest_items,
        "launchers": launchers,
        "import_verification": import_info,
    }


def build_r3a_geometry_showcase(
    showcase_dir: str | Path,
    variants: list[dict[str, str]],
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    *,
    title: str = "Forge3D R3-A — Untextured Regional Geometry Comparison",
    auto_import: bool = True,
) -> dict[str, Any]:
    """Build standalone interactive Godot 4.7.2 neutral-clay geometry comparison showcase.

    Forces identical neutral studio clay override on every variant inside the showcase controller
    so geometry, eye sockets, nostrils, horns, and neck seams are judged purely without textures.
    """
    sdir = Path(showcase_dir).resolve()
    assets_dir = sdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    for old_f in assets_dir.glob("*.glb*"):
        try:
            old_f.unlink()
        except OSError:
            pass

    copied_relpaths: list[str] = []
    manifest_items: list[dict[str, str]] = []
    ext_res_lines: list[str] = []
    node_lines: list[str] = []

    for idx, entry in enumerate(variants):
        lbl = str(entry["label"])
        stem = str(entry["file_stem"])
        src = Path(entry["glb_path"]).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Variant GLB missing for R3-A showcase: {src}")
        dst = assets_dir / f"{stem}.glb"
        shutil.copy2(src, dst)
        rel = f"assets/{stem}.glb"
        copied_relpaths.append(rel)
        res_id = f"{idx + 2}_var_{stem.lower()}"
        ext_res_lines.append(f'[ext_resource type="PackedScene" path="res://{rel}" id="{res_id}"]')
        vis = "true" if idx == 0 else "false"
        node_lines.append(
            f'[node name="{stem}" parent="Candidates" instance=ExtResource("{res_id}")]\n'
            f"visible = {vis}\n"
        )
        manifest_items.append({"label": lbl, "node_name": stem})

    (sdir / "candidates.json").write_text(
        json.dumps({"blind_mode_default": False, "clay_override": True, "candidates": manifest_items}, indent=2),
        encoding="utf-8",
    )
    (sdir / "project.godot").write_text(
        "[application]\n"
        f'config/name="{title}"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7", "Forward Plus")\n'
        "[display]\n"
        "window/size/viewport_width=1440\n"
        "window/size/viewport_height=880\n",
        encoding="utf-8",
    )

    load_steps = 8 + len(variants)
    tscn_text = (
        f"[gd_scene load_steps={load_steps} format=3]\n\n"
        '[ext_resource type="Script" path="res://r3a_showcase.gd" id="1_ctrl"]\n'
        + "\n".join(ext_res_lines)
        + """

[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_studio"]
sky_top_color = Color(0.42, 0.44, 0.48, 1)
sky_horizon_color = Color(0.52, 0.54, 0.58, 1)
ground_bottom_color = Color(0.24, 0.26, 0.29, 1)
ground_horizon_color = Color(0.34, 0.36, 0.40, 1)
sky_energy_multiplier = 0.80
ground_energy_multiplier = 0.70

[sub_resource type="Sky" id="Sky_studio"]
sky_material = SubResource("ProceduralSkyMaterial_studio")

[sub_resource type="Environment" id="Environment_studio"]
background_mode = 1
background_color = Color(0.20, 0.22, 0.25, 1)
sky = SubResource("Sky_studio")
ambient_light_source = 3
ambient_light_sky_contribution = 1.0
ambient_light_energy = 0.42
reflected_light_source = 2
tonemap_mode = 4
tonemap_exposure = 0.78

[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.16, 0.17, 0.20, 1)
roughness = 0.92
metallic = 0.0

[sub_resource type="PlaneMesh" id="PlaneMesh_floor"]
material = SubResource("StandardMaterial3D_floor")
size = Vector2(36, 36)

[node name="Forge3D_Showcase_R3A" type="Node3D"]
script = ExtResource("1_ctrl")

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_studio")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-34, 34, 0)
light_color = Color(1, 0.99, 0.97, 1)
light_energy = 1.05
shadow_enabled = true

[node name="FillLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-28, -48, 0)
light_color = Color(0.94, 0.97, 1, 1)
light_energy = 0.38

[node name="RimLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-24, 152, 0)
light_color = Color(0.99, 0.99, 1, 1)
light_energy = 0.36

[node name="StudioFloor" type="MeshInstance3D" parent="."]
mesh = SubResource("PlaneMesh_floor")

[node name="Candidates" type="Node3D" parent="."]
"""
        + "\n".join(node_lines)
        + """
[node name="Camera3D" type="Camera3D" parent="."]
fov = 34.0
near = 0.03
far = 120.0

[node name="HUD" type="CanvasLayer" parent="."]

[node name="ActiveBadge" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 14.0
offset_right = 1180.0
offset_bottom = 52.0
theme_override_colors/font_color = Color(0.98, 0.96, 0.88, 1)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.85)
theme_override_font_sizes/font_size = 22
text = "R3-A Neutral Clay Geometry"

[node name="ControlsLabel" type="Label" parent="HUD"]
offset_left = 20.0
offset_top = 52.0
offset_right = 1320.0
offset_bottom = 104.0
theme_override_colors/font_color = Color(0.90, 0.93, 0.98, 0.92)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.78)
theme_override_font_sizes/font_size = 14
text = "Drag: Orbit  •  Middle/Shift+Drag: Pan  •  Scroll: Zoom  •  [1-4 / Left / Right] Switch Geometry (camera & light preserved!)
[F] Front  [B] Back  [Q] Left  [E] Right  [H] Head/Eyes  [G] Gameplay  [R] Reset  •  [J/K] Light Yaw  •  [W] Clay / Wireframe Toggle"
"""
    )
    (sdir / "showcase.tscn").write_text(tscn_text, encoding="utf-8")

    gd_script = r"""extends Node3D

@onready var cam: Camera3D = $Camera3D
@onready var key_light: DirectionalLight3D = $KeyLight
@onready var cands_root: Node3D = $Candidates
@onready var active_badge: Label = $HUD/ActiveBadge
@onready var floor_mesh: MeshInstance3D = $StudioFloor

var candidates: Array = []
var active_idx: int = 0
var key_yaw_deg: float = 34.0
var wire_mode: bool = false
var clay_mat: StandardMaterial3D

var asset_center: Vector3 = Vector3(0.0, 1.0, 0.0)
var asset_extent: float = 2.0
var yaw: float = 0.38
var pitch: float = 0.16
var distance: float = 3.8
var target: Vector3 = Vector3(0.0, 1.0, 0.0)
var goal_yaw: float = 0.38
var goal_pitch: float = 0.16
var goal_distance: float = 3.8
var goal_target: Vector3 = Vector3(0.0, 1.0, 0.0)
var _orbiting: bool = false
var _panning: bool = false

func _ready() -> void:
	RenderingServer.set_debug_generate_wireframes(true)
	clay_mat = StandardMaterial3D.new()
	clay_mat.albedo_color = Color(0.62, 0.60, 0.58, 1.0)
	clay_mat.roughness = 0.72
	clay_mat.metallic = 0.0
	clay_mat.specular_mode = BaseMaterial3D.SPECULAR_SCHLICK_GGX

	var f := FileAccess.open("res://candidates.json", FileAccess.READ)
	var meta: Dictionary = JSON.parse_string(f.get_as_text())
	f.close()
	var items: Array = meta.get("candidates", [])
	for item in items:
		var nd := cands_root.get_node_or_null(str(item["node_name"])) as Node3D
		if nd != null:
			_apply_clay_override(nd)
			candidates.append({"label": str(item["label"]), "node": nd})

	if candidates.size() > 0:
		var aabb := _compute_aabb(candidates[0]["node"])
		for c in candidates:
			var ca := _compute_aabb(c["node"])
			c["node"].position.y += -ca.position.y
		floor_mesh.position.y = 0.0
		asset_center = Vector3(aabb.position.x + aabb.size.x * 0.5, aabb.size.y * 0.5, aabb.position.z + aabb.size.z * 0.5)
		asset_extent = maxf(aabb.size.x, maxf(aabb.size.y, aabb.size.z))
		target = asset_center
		goal_target = asset_center
		distance = asset_extent * 1.95
		goal_distance = distance

	_select_candidate(0)
	_apply_camera()

func _apply_clay_override(root: Node3D) -> void:
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			mi.material_override = clay_mat
		for ch in nd.get_children():
			stk.append(ch)

func _compute_aabb(root: Node3D) -> AABB:
	var first := true
	var out := AABB()
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh != null:
				var ba := mi.global_transform * mi.mesh.get_aabb()
				if first:
					out = ba; first = false
				else:
					out = out.merge(ba)
		for ch in nd.get_children():
			stk.append(ch)
	return out

func _select_candidate(idx: int) -> void:
	if candidates.is_empty():
		return
	active_idx = posmod(idx, candidates.size())
	for i in range(candidates.size()):
		candidates[i]["node"].visible = (i == active_idx)
	_update_hud()

func _update_hud() -> void:
	if candidates.is_empty():
		active_badge.text = "No Geometry Loaded"
		return
	var wm := "Wireframe" if wire_mode else "Neutral Clay"
	active_badge.text = "%s  (%d / %d)  —  %s  •  Key Yaw: %d°" % [
		candidates[active_idx]["label"], active_idx + 1, candidates.size(), wm, int(round(key_yaw_deg))
	]

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if Input.is_key_pressed(KEY_SHIFT):
				_panning = mb.pressed; _orbiting = false
			else:
				_orbiting = mb.pressed; _panning = false
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			_orbiting = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_panning = mb.pressed
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			goal_distance = clampf(goal_distance * 0.88, 0.22, 20.0)
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			goal_distance = clampf(goal_distance * 1.14, 0.22, 20.0)
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _orbiting:
			goal_yaw -= mm.relative.x * 0.0065
			goal_pitch = clampf(goal_pitch + mm.relative.y * 0.0055, -0.45, 1.42)
		elif _panning:
			var sc := goal_distance * 0.0014
			goal_target -= cam.global_transform.basis.x * mm.relative.x * sc
			goal_target += cam.global_transform.basis.y * mm.relative.y * sc
	elif event is InputEventKey:
		var ke := event as InputEventKey
		if ke.pressed and not ke.echo:
			match ke.keycode:
				KEY_1: _select_candidate(0)
				KEY_2: _select_candidate(1)
				KEY_3: _select_candidate(2)
				KEY_4: _select_candidate(3)
				KEY_LEFT: _select_candidate(active_idx - 1)
				KEY_RIGHT: _select_candidate(active_idx + 1)
				KEY_F: goal_target = asset_center; goal_distance = asset_extent * 1.95; goal_yaw = 0.0; goal_pitch = 0.06
				KEY_B: goal_target = asset_center; goal_distance = asset_extent * 1.95; goal_yaw = PI; goal_pitch = 0.08
				KEY_Q: goal_target = asset_center; goal_distance = asset_extent * 1.95; goal_yaw = PI * 0.5; goal_pitch = 0.06
				KEY_E: goal_target = asset_center; goal_distance = asset_extent * 1.95; goal_yaw = -PI * 0.5; goal_pitch = 0.06
				KEY_H: goal_target = asset_center + Vector3(0.0, asset_extent * 0.34, asset_extent * 0.24); goal_distance = asset_extent * 0.55; goal_yaw = 0.14; goal_pitch = 0.06
				KEY_G: goal_target = asset_center; goal_distance = asset_extent * 3.8; goal_yaw = 0.52; goal_pitch = 0.34
				KEY_R: goal_target = asset_center; goal_distance = asset_extent * 1.95; goal_yaw = 0.38; goal_pitch = 0.16
				KEY_W:
					wire_mode = not wire_mode
					get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if wire_mode else Viewport.DEBUG_DRAW_DISABLED
					_update_hud()

func _process(delta: float) -> void:
	if Input.is_key_pressed(KEY_J):
		key_yaw_deg = fposmod(key_yaw_deg - 42.0 * delta + 180.0, 360.0) - 180.0
		key_light.rotation_degrees = Vector3(-34.0, key_yaw_deg, 0.0)
		_update_hud()
	if Input.is_key_pressed(KEY_K):
		key_yaw_deg = fposmod(key_yaw_deg + 42.0 * delta + 180.0, 360.0) - 180.0
		key_light.rotation_degrees = Vector3(-34.0, key_yaw_deg, 0.0)
		_update_hud()
	var k := minf(1.0, delta * 10.0)
	yaw = lerpf(yaw, goal_yaw, k)
	pitch = lerpf(pitch, goal_pitch, k)
	distance = lerpf(distance, goal_distance, k)
	target = target.lerp(goal_target, k)
	_apply_camera()

func _apply_camera() -> void:
	var cp := cos(pitch)
	var offset := Vector3(sin(yaw) * cp * distance, sin(pitch) * distance, cos(yaw) * cp * distance)
	cam.look_at_from_position(target + offset, target, Vector3.UP)
"""
    (sdir / "r3a_showcase.gd").write_text(gd_script, encoding="utf-8")

    launchers = write_windows_showcase_launcher(
        sdir, godot_exe, base_name="Launch_R3A_Showcase", title=title,
    )
    import_info: dict[str, Any] = {"ok": False, "import_ran": False}
    if auto_import:
        # Neutral clay meshes have zero embedded PBR textures, so pass verify_pbr=False or check scene import
        import_info = import_and_verify_godot_project(sdir, godot_exe, copied_relpaths)

    return {
        "showcase_dir": str(sdir),
        "variants": manifest_items,
        "launchers": launchers,
        "import_verification": import_info,
    }


_VERIFY_RIGGED_GD = r"""extends SceneTree

func _init():
	var glb_path = "res://assets/R3B_Reconstructed_Textured.glb"
	if not FileAccess.file_exists(glb_path):
		glb_path = "res://assets/R3B_Reconstructed_Clay.glb"
	var res = ResourceLoader.load(glb_path)
	if res == null:
		print("FORGE3D_RIGGED_VERIFY:" + JSON.stringify({"ok": false, "error": "Failed to load " + glb_path}))
		quit(2)
		return
	var root = res.instantiate()
	var meshes = 0
	var mesh_names = []
	var mat_names = []
	var skels = 0
	var bone_names = []
	var anim_players = 0
	var anim_names = []
	var blend_shapes = 0
	var mats_total = 0
	var mats_albedo = 0
	var mats_normal = 0
	var mats_rough = 0
	var mats_metal = 0
	var mats_ao = 0
	var stack = [root]
	while stack.size() > 0:
		var nd = stack.pop_back()
		if nd is Skeleton3D:
			skels += 1
			var sk := nd as Skeleton3D
			for bi in range(sk.get_bone_count()):
				bone_names.append(sk.get_bone_name(bi))
		if nd is AnimationPlayer:
			anim_players += 1
			var ap := nd as AnimationPlayer
			for an in ap.get_animation_list():
				if an != "RESET":
					anim_names.append(str(an))
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh != null:
				meshes += 1
				mesh_names.append(mi.name)
				blend_shapes += mi.get_blend_shape_count()
				for si in range(mi.mesh.get_surface_count()):
					var mat = mi.mesh.surface_get_material(si)
					if mat is BaseMaterial3D:
						mats_total += 1
						mat_names.append(mat.resource_name)
						if mat.albedo_texture != null: mats_albedo += 1
						if mat.normal_enabled and mat.normal_texture != null: mats_normal += 1
						if mat.roughness_texture != null: mats_rough += 1
						if mat.metallic_texture != null: mats_metal += 1
						if mat.ao_enabled and mat.ao_texture != null: mats_ao += 1
		for ch in nd.get_children():
			stack.append(ch)
	root.free()
	var out = {
		"ok": (meshes > 0 and skels > 0 and bone_names.size() > 0),
		"glb_loaded": glb_path,
		"meshes": meshes,
		"mesh_names": mesh_names,
		"skeleton_count": skels,
		"bone_count": bone_names.size(),
		"bone_names": bone_names,
		"animation_player_count": anim_players,
		"animation_count": anim_names.size(),
		"animation_names": anim_names,
		"blend_shape_count": blend_shapes,
		"mats_total": mats_total,
		"mats_albedo": mats_albedo,
		"mats_normal": mats_normal,
		"mats_roughness": mats_rough,
		"mats_metallic": mats_metal,
		"mats_ao": mats_ao,
	}
	print("FORGE3D_RIGGED_VERIFY:" + JSON.stringify(out))
	quit(0)
"""


def verify_rigged_glb_in_godot_project(
    project_dir: str | Path,
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    *,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Verify Skeleton3D, bones, AnimationPlayer clips, materials & zero errors inside Godot 4.7.2."""
    pdir = Path(project_dir).resolve()
    gexe = Path(godot_exe).resolve()
    if not gexe.exists():
        return {"ok": False, "error": f"Godot executable not found: {gexe}"}
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    sc_path = pdir / "_verify_rigged.gd"
    payload: dict[str, Any] = {}
    errors: list[str] = []
    rc = -1
    try:
        sc_path.write_text(_VERIFY_RIGGED_GD, encoding="utf-8")
        proc = subprocess.run(
            [str(gexe), "--headless", "--path", str(pdir), "--script", "res://_verify_rigged.gd", "--quit"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=cflags,
        )
        rc = proc.returncode
        for ln in (proc.stdout + "\n" + proc.stderr).splitlines():
            ls = ln.strip()
            if ls.startswith("ERROR:") or ls.startswith("SCRIPT ERROR:") or "No loader found" in ls:
                errors.append(ls)
            if ls.startswith("FORGE3D_RIGGED_VERIFY:"):
                payload = json.loads(ls.split("FORGE3D_RIGGED_VERIFY:", 1)[1])
    finally:
        for fp in (sc_path, pdir / "_verify_rigged.gd.uid"):
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
    ok = (rc == 0) and bool(payload.get("ok")) and len(errors) == 0
    return {"ok": ok, "rc": rc, "errors": errors, **payload}


def build_r3b_facial_anatomy_showcase(
    showcase_dir: str | Path,
    *,
    original_static_glb: str | Path,
    reconstructed_clay_glb: str | Path,
    reconstructed_textured_glb: str | Path | None = None,
    head_focus_bl: list[float] | None = None,
    eye_focus_bl: list[float] | None = None,
    mouth_focus_bl: list[float] | None = None,
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    title: str = "Forge3D R3-B — Functional Facial Anatomy & Movement",
    auto_import: bool = True,
    capture_screenshots: bool = False,
) -> dict[str, Any]:
    """Build standalone interactive Godot 4.7.2 R3-B showcase with real Skeleton3D & AnimationPlayer."""
    sdir = Path(showcase_dir).resolve()
    assets_dir = sdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    for old_f in assets_dir.glob("*.glb*"):
        try:
            old_f.unlink()
        except OSError:
            pass

    copies = [
        ("Original_Static", Path(original_static_glb).resolve()),
        ("R3B_Reconstructed_Clay", Path(reconstructed_clay_glb).resolve()),
    ]
    has_tex = bool(reconstructed_textured_glb and Path(reconstructed_textured_glb).exists())
    if has_tex:
        copies.append(("R3B_Reconstructed_Textured", Path(reconstructed_textured_glb).resolve()))

    copied_relpaths: list[str] = []
    for stem, src in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing showcase GLB: {src}")
        shutil.copy2(src, assets_dir / f"{stem}.glb")
        copied_relpaths.append(f"assets/{stem}.glb")

    # Convert Blender Z-up focus points -> glTF/Godot Y-up (x, z, -y)
    def _bl_to_gd(pt: list[float] | None, fallback: list[float]) -> list[float]:
        p = pt if (pt and len(pt) == 3) else fallback
        return [round(float(p[0]), 4), round(float(p[2]), 4), round(-float(p[1]), 4)]

    hf = _bl_to_gd(head_focus_bl, [0.0, -0.52, 0.78])
    ef = _bl_to_gd(eye_focus_bl, [0.0, -0.68, 0.84])
    mf = _bl_to_gd(mouth_focus_bl, [0.0, -0.68, 0.71])

    meta = {
        "has_textured": has_tex,
        "head_focus_gd": hf,
        "eye_focus_gd": ef,
        "mouth_focus_gd": mf,
        "source_note": "All facial movements drive REAL exported Skeleton3D bones & AnimationPlayer clips.",
    }
    (sdir / "r3b_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    (sdir / "project.godot").write_text(
        "[application]\n"
        f'config/name="{title}"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7", "Forward Plus")\n'
        "[display]\n"
        "window/size/viewport_width=1440\n"
        "window/size/viewport_height=900\n",
        encoding="utf-8",
    )

    ext_tex = (
        '[ext_resource type="PackedScene" path="res://assets/R3B_Reconstructed_Textured.glb" id="4_r3b_tex"]\n'
        if has_tex
        else ""
    )
    node_tex = (
        '[node name="R3B_Textured" parent="Models" instance=ExtResource("4_r3b_tex")]\nvisible = true\n'
        if has_tex
        else ""
    )
    clay_vis = "false" if has_tex else "true"
    load_steps = 10 + (1 if has_tex else 0)

    tscn_text = f"""[gd_scene load_steps={load_steps} format=3]

[ext_resource type="Script" path="res://r3b_showcase.gd" id="1_ctrl"]
[ext_resource type="PackedScene" path="res://assets/Original_Static.glb" id="2_orig"]
[ext_resource type="PackedScene" path="res://assets/R3B_Reconstructed_Clay.glb" id="3_r3b_clay"]
{ext_tex}
[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_studio"]
sky_top_color = Color(0.42, 0.44, 0.48, 1)
sky_horizon_color = Color(0.52, 0.54, 0.58, 1)
ground_bottom_color = Color(0.24, 0.26, 0.29, 1)
ground_horizon_color = Color(0.34, 0.36, 0.40, 1)
sky_energy_multiplier = 0.80
ground_energy_multiplier = 0.70

[sub_resource type="Sky" id="Sky_studio"]
sky_material = SubResource("ProceduralSkyMaterial_studio")

[sub_resource type="Environment" id="Environment_studio"]
background_mode = 1
background_color = Color(0.20, 0.22, 0.25, 1)
sky = SubResource("Sky_studio")
ambient_light_source = 3
ambient_light_sky_contribution = 1.0
ambient_light_energy = 0.46
reflected_light_source = 2
tonemap_mode = 4
tonemap_exposure = 0.80

[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.16, 0.17, 0.20, 1)
roughness = 0.92
metallic = 0.0

[sub_resource type="PlaneMesh" id="PlaneMesh_floor"]
material = SubResource("StandardMaterial3D_floor")
size = Vector2(36, 36)

[node name="Forge3D_Showcase_R3B" type="Node3D"]
script = ExtResource("1_ctrl")

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_studio")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-34, 34, 0)
light_color = Color(1, 0.99, 0.97, 1)
light_energy = 1.08
shadow_enabled = true

[node name="FillLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-28, -48, 0)
light_color = Color(0.94, 0.97, 1, 1)
light_energy = 0.42

[node name="RimLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-24, 152, 0)
light_color = Color(0.99, 0.99, 1, 1)
light_energy = 0.38

[node name="StudioFloor" type="MeshInstance3D" parent="."]
mesh = SubResource("PlaneMesh_floor")

[node name="Models" type="Node3D" parent="."]

[node name="Original_Static" parent="Models" instance=ExtResource("2_orig")]
visible = false

[node name="R3B_Clay" parent="Models" instance=ExtResource("3_r3b_clay")]
visible = {clay_vis}

{node_tex}
[node name="Camera3D" type="Camera3D" parent="."]
fov = 34.0
near = 0.02
far = 120.0

[node name="HUD" type="CanvasLayer" parent="."]

[node name="ActiveBadge" type="Label" parent="HUD"]
offset_left = 18.0
offset_top = 12.0
offset_right = 1380.0
offset_bottom = 42.0
theme_override_colors/font_color = Color(0.98, 0.96, 0.88, 1)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.85)
theme_override_font_sizes/font_size = 18
text = "Forge3D R3-B — Functional Facial Anatomy"

[node name="ControlsLabel" type="Label" parent="HUD"]
offset_left = 18.0
offset_top = 830.0
offset_right = 1420.0
offset_bottom = 892.0
theme_override_colors/font_color = Color(0.90, 0.93, 0.98, 0.94)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.88)
theme_override_font_sizes/font_size = 13
text = "Drag: Orbit  •  Middle/Shift+Drag: Pan  •  Scroll: Zoom  •  [O] Original vs R3-B  •  [M] Clay / Material Preview  •  [W] Wireframe  •  [J/K] Light Yaw
[1] Eye Close-Up  [2] Mouth Close-Up  [H] Head 3/4  [F] Front  [Q/E] Side  [R] Reset  •  [Space] Play/Pause Exported Combined Demo
[Arrows] Eye Gaze  •  [B] Blink (Open/Partial/Full)  •  [V/N] Open/Close Jaw  •  [T] Tongue Move  •  [0] Neutral"
"""
    (sdir / "showcase.tscn").write_text(tscn_text, encoding="utf-8")

    gd_script = r"""extends Node3D

@onready var cam: Camera3D = $Camera3D
@onready var key_light: DirectionalLight3D = $KeyLight
@onready var models_root: Node3D = $Models
@onready var active_badge: Label = $HUD/ActiveBadge
@onready var floor_mesh: MeshInstance3D = $StudioFloor

var orig_node: Node3D
var r3b_clay_node: Node3D
var r3b_tex_node: Node3D
var active_skel: Skeleton3D
var active_ap: AnimationPlayer

var show_original: bool = false
var material_mode: bool = true
var wire_mode: bool = false
var playing_demo: bool = false
var key_yaw_deg: float = 34.0
var floor_y_offset: float = 0.0

var head_focus: Vector3 = Vector3(0.0, 0.78, 0.52)
var eye_focus: Vector3 = Vector3(0.0, 0.84, 0.68)
var mouth_focus: Vector3 = Vector3(0.0, 0.71, 0.68)

var yaw: float = 0.42
var pitch: float = 0.12
var distance: float = 1.45
var target: Vector3 = Vector3(0.0, 0.78, 0.52)
var goal_yaw: float = 0.42
var goal_pitch: float = 0.12
var goal_distance: float = 1.45
var goal_target: Vector3 = Vector3(0.0, 0.78, 0.52)
var _orbiting: bool = false
var _panning: bool = false

var blink_state: int = 0  # 0=open, 1=partial, 2=full
var jaw_step: int = 0     # 0=closed, 1=partial, 2=roar
var tongue_active: bool = false
var gaze_yaw_rad: float = 0.0
var gaze_pitch_rad: float = 0.0
var current_clip: String = "00_Neutral"
var clay_mat: StandardMaterial3D

func _ready() -> void:
	RenderingServer.set_debug_generate_wireframes(true)
	clay_mat = StandardMaterial3D.new()
	clay_mat.albedo_color = Color(0.62, 0.60, 0.58, 1.0)
	clay_mat.roughness = 0.70
	clay_mat.metallic = 0.0

	var f := FileAccess.open("res://r3b_meta.json", FileAccess.READ)
	var meta: Dictionary = JSON.parse_string(f.get_as_text())
	f.close()
	var hf: Array = meta.get("head_focus_gd", [0.0, 0.78, 0.52])
	var ef: Array = meta.get("eye_focus_gd", [0.0, 0.84, 0.68])
	var mf: Array = meta.get("mouth_focus_gd", [0.0, 0.71, 0.68])
	head_focus = Vector3(hf[0], hf[1], hf[2])
	eye_focus = Vector3(ef[0], ef[1], ef[2])
	mouth_focus = Vector3(mf[0], mf[1], mf[2])

	orig_node = models_root.get_node_or_null("Original_Static") as Node3D
	r3b_clay_node = models_root.get_node_or_null("R3B_Clay") as Node3D
	r3b_tex_node = models_root.get_node_or_null("R3B_Textured") as Node3D
	material_mode = (r3b_tex_node != null)

	# Align floor strictly beneath the reconstructed asset without altering bone origins
	var ref_node: Node3D = r3b_tex_node if r3b_tex_node != null else r3b_clay_node
	if ref_node != null:
		var aabb := _compute_aabb(ref_node)
		floor_y_offset = -aabb.position.y
		for nd in [orig_node, r3b_clay_node, r3b_tex_node]:
			if nd != null:
				nd.position.y += floor_y_offset
		head_focus.y += floor_y_offset
		eye_focus.y += floor_y_offset
		mouth_focus.y += floor_y_offset

	_apply_clay_override(orig_node)
	target = head_focus; goal_target = head_focus
	distance = 1.45; goal_distance = 1.45
	_refresh_active_model()

	# Optional headless/Vulkan automated screenshot mode: -- --shot=<name> --out=<png>
	var args := OS.get_cmdline_user_args()
	var shot_name := ""
	var out_path := ""
	for a in args:
		if a.begins_with("--shot="): shot_name = a.substr(7)
		elif a.begins_with("--out="): out_path = a.substr(6)
	if shot_name != "" and out_path != "":
		await _capture_auto_shot(shot_name, out_path)

func _compute_aabb(root: Node3D) -> AABB:
	var first := true
	var out := AABB()
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			var mi := nd as MeshInstance3D
			if mi.mesh != null:
				var ba := mi.global_transform * mi.mesh.get_aabb()
				if first: out = ba; first = false
				else: out = out.merge(ba)
		for ch in nd.get_children(): stk.append(ch)
	return out

func _apply_clay_override(root: Node3D) -> void:
	if root == null: return
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			(nd as MeshInstance3D).material_override = clay_mat
		for ch in nd.get_children(): stk.append(ch)

func _find_rig(root: Node3D) -> void:
	active_skel = null
	active_ap = null
	if root == null: return
	var stk := [root]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is Skeleton3D and active_skel == null:
			active_skel = nd as Skeleton3D
		elif nd is AnimationPlayer and active_ap == null:
			active_ap = nd as AnimationPlayer
		for ch in nd.get_children(): stk.append(ch)

func _refresh_active_model() -> void:
	if orig_node != null: orig_node.visible = show_original
	var use_tex := (not show_original) and material_mode and (r3b_tex_node != null)
	if r3b_tex_node != null: r3b_tex_node.visible = use_tex
	if r3b_clay_node != null: r3b_clay_node.visible = (not show_original) and (not use_tex)
	var cur: Node3D = orig_node if show_original else (r3b_tex_node if use_tex else r3b_clay_node)
	_find_rig(cur)
	if active_ap != null and active_ap.has_animation(current_clip):
		active_ap.play(current_clip)
		if not playing_demo:
			active_ap.pause()
	_update_hud()

func _play_pose(clip_name: String, loop_demo: bool = false) -> void:
	playing_demo = loop_demo
	current_clip = clip_name
	if active_ap != null and active_ap.has_animation(clip_name):
		active_ap.play(clip_name)
		if loop_demo:
			active_ap.get_animation(clip_name).loop_mode = Animation.LOOP_LINEAR
		else:
			active_ap.seek(0.0, true)
			active_ap.pause()
	_update_hud()

func _update_hud() -> void:
	var model_lbl := "Original Static R3-A" if show_original else ("R3-B Material Preview" if (material_mode and r3b_tex_node != null) else "R3-B Neutral Clay")
	var wm := "Wireframe" if wire_mode else "Shaded"
	var rig_lbl := "REAL Skeleton3D + AnimationPlayer" if (not show_original and active_ap != null) else "Static Mesh"
	active_badge.text = "%s  •  %s  •  Pose: %s  •  [%s]  •  Key Yaw: %d°" % [model_lbl, wm, current_clip, rig_lbl, int(round(key_yaw_deg))]

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if Input.is_key_pressed(KEY_SHIFT): _panning = mb.pressed; _orbiting = false
			else: _orbiting = mb.pressed; _panning = false
		elif mb.button_index == MOUSE_BUTTON_RIGHT: _orbiting = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_MIDDLE: _panning = mb.pressed
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_UP: goal_distance = clampf(goal_distance * 0.88, 0.14, 16.0)
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_DOWN: goal_distance = clampf(goal_distance * 1.14, 0.14, 16.0)
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _orbiting:
			goal_yaw -= mm.relative.x * 0.0065
			goal_pitch = clampf(goal_pitch + mm.relative.y * 0.0055, -0.55, 1.42)
		elif _panning:
			var sc := goal_distance * 0.0014
			goal_target -= cam.global_transform.basis.x * mm.relative.x * sc
			goal_target += cam.global_transform.basis.y * mm.relative.y * sc
	elif event is InputEventKey:
		var ke := event as InputEventKey
		if ke.pressed and not ke.echo:
			match ke.keycode:
				KEY_O: show_original = not show_original; _refresh_active_model()
				KEY_M: material_mode = not material_mode; show_original = false; _refresh_active_model()
				KEY_W:
					wire_mode = not wire_mode
					get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if wire_mode else Viewport.DEBUG_DRAW_DISABLED
					_update_hud()
				KEY_1: goal_target = eye_focus; goal_distance = 0.56; goal_yaw = 0.25; goal_pitch = 0.04
				KEY_2: goal_target = mouth_focus; goal_distance = 0.62; goal_yaw = 0.36; goal_pitch = 0.04
				KEY_H: goal_target = head_focus; goal_distance = 1.35; goal_yaw = 0.48; goal_pitch = 0.10
				KEY_F: goal_target = head_focus; goal_distance = 1.35; goal_yaw = 0.0; goal_pitch = 0.06
				KEY_Q: goal_target = head_focus; goal_distance = 1.35; goal_yaw = PI * 0.5; goal_pitch = 0.06
				KEY_E: goal_target = head_focus; goal_distance = 1.35; goal_yaw = -PI * 0.5; goal_pitch = 0.06
				KEY_R: goal_target = head_focus; goal_distance = 1.45; goal_yaw = 0.42; goal_pitch = 0.12
				KEY_SPACE:
					if playing_demo:
						playing_demo = false
						if active_ap != null: active_ap.pause()
						_update_hud()
					else:
						_play_pose("10_Combined_Demo", true)
				KEY_LEFT: _play_pose("01_Gaze_Left")
				KEY_RIGHT: _play_pose("02_Gaze_Right")
				KEY_UP: _play_pose("03_Gaze_Up")
				KEY_DOWN: _play_pose("04_Gaze_Down")
				KEY_B:
					blink_state = (blink_state + 1) % 3
					_play_pose(["00_Neutral", "05_Blink_Partial", "06_Blink_Full"][blink_state])
				KEY_V:
					jaw_step = mini(2, jaw_step + 1)
					_play_pose(["00_Neutral", "07_Mouth_Partial", "08_Mouth_Roar"][jaw_step])
				KEY_N:
					jaw_step = maxi(0, jaw_step - 1)
					_play_pose(["00_Neutral", "07_Mouth_Partial", "08_Mouth_Roar"][jaw_step])
				KEY_T:
					tongue_active = not tongue_active
					_play_pose("09_Tongue_Move" if tongue_active else "08_Mouth_Roar")
				KEY_0:
					blink_state = 0; jaw_step = 0; tongue_active = false
					_play_pose("00_Neutral")

func _process(delta: float) -> void:
	if Input.is_key_pressed(KEY_J):
		key_yaw_deg = fposmod(key_yaw_deg - 42.0 * delta + 180.0, 360.0) - 180.0
		key_light.rotation_degrees = Vector3(-34.0, key_yaw_deg, 0.0)
		_update_hud()
	if Input.is_key_pressed(KEY_K):
		key_yaw_deg = fposmod(key_yaw_deg + 42.0 * delta + 180.0, 360.0) - 180.0
		key_light.rotation_degrees = Vector3(-34.0, key_yaw_deg, 0.0)
		_update_hud()
	var k := minf(1.0, delta * 10.0)
	yaw = lerpf(yaw, goal_yaw, k)
	pitch = lerpf(pitch, goal_pitch, k)
	distance = lerpf(distance, goal_distance, k)
	target = target.lerp(goal_target, k)
	_apply_camera()

func _apply_camera() -> void:
	var cp := cos(pitch)
	var offset := Vector3(sin(yaw) * cp * distance, sin(pitch) * distance, cos(yaw) * cp * distance)
	cam.look_at_from_position(target + offset, target, Vector3.UP)

func _capture_auto_shot(shot_name: String, out_path: String) -> void:
	match shot_name:
		"clay_neutral":
			show_original = false; material_mode = false; _refresh_active_model(); _play_pose("00_Neutral")
			target = head_focus; goal_target = head_focus; yaw = 0.42; goal_yaw = 0.42; pitch = 0.08; goal_pitch = 0.08; distance = 1.25; goal_distance = 1.25
		"mat_neutral":
			show_original = false; material_mode = true; _refresh_active_model(); _play_pose("00_Neutral")
			target = head_focus; goal_target = head_focus; yaw = 0.36; goal_yaw = 0.36; pitch = 0.08; goal_pitch = 0.08; distance = 1.25; goal_distance = 1.25
		"eye_closeup":
			show_original = false; material_mode = true; _refresh_active_model(); _play_pose("00_Neutral")
			target = eye_focus; goal_target = eye_focus; yaw = 0.28; goal_yaw = 0.28; pitch = 0.04; goal_pitch = 0.04; distance = 0.62; goal_distance = 0.62
		"roar_open":
			show_original = false; material_mode = true; _refresh_active_model(); _play_pose("08_Mouth_Roar")
			target = mouth_focus; goal_target = mouth_focus; yaw = 0.44; goal_yaw = 0.44; pitch = 0.04; goal_pitch = 0.04; distance = 0.72; goal_distance = 0.72
		"wireframe_roar":
			show_original = false; material_mode = false; wire_mode = true; _refresh_active_model(); _play_pose("08_Mouth_Roar")
			get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME
			target = mouth_focus; goal_target = mouth_focus; yaw = 0.44; goal_yaw = 0.44; pitch = 0.04; goal_pitch = 0.04; distance = 0.72; goal_distance = 0.72
	_apply_camera()
	for _i in range(8):
		await get_tree().process_frame
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_path)
	get_tree().quit(0)
"""
    (sdir / "r3b_showcase.gd").write_text(gd_script, encoding="utf-8")

    launchers = write_windows_showcase_launcher(
        sdir, godot_exe, base_name="Launch_R3B_Showcase", title=title,
    )
    import_info: dict[str, Any] = {"ok": False, "import_ran": False}
    rig_verify: dict[str, Any] = {"ok": False}
    shot_paths: dict[str, str] = {}
    if auto_import:
        import_info = import_and_verify_godot_project(sdir, godot_exe, copied_relpaths)
        rig_verify = verify_rigged_glb_in_godot_project(sdir, godot_exe)
        if capture_screenshots and Path(godot_exe).exists():
            shots_dir = sdir / "_verify_shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            gexe_str = str(Path(godot_exe).resolve())
            for sn in ("clay_neutral", "mat_neutral", "eye_closeup", "roar_open", "wireframe_roar"):
                op = shots_dir / f"godot_{sn}.png"
                try:
                    subprocess.run(
                        [gexe_str, "--path", str(sdir), "--", f"--shot={sn}", f"--out={op}"],
                        capture_output=True,
                        text=True,
                        timeout=60.0,
                    )
                    if op.exists():
                        shot_paths[sn] = str(op)
                except Exception:
                    pass

    return {
        "showcase_dir": str(sdir),
        "launchers": launchers,
        "import_verification": import_info,
        "rig_verification": rig_verify,
        "screenshots": shot_paths,
    }
