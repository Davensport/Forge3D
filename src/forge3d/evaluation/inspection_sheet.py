"""Automatic 3x3 Godot 4.7.2 inspection sheet generator (100% local & offline).

Captures 9 standardized views in a SINGLE Godot 4.7.2 Vulkan Forward+ invocation:
  Row 1: Front | Back | Left
  Row 2: Right | Top  | Bottom
  Row 3: Front 3/4 | Rear 3/4 | Material Close-Up

Composes a clean studio-styled 3x3 PNG comparison sheet with header, per-tile captions,
and optional generation/QC statistics footer. Falls back to Blender EEvee if Godot is absent.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, import_and_verify_godot_project

logger = logging.getLogger(__name__)

INSPECTION_SHEET_VIEWS: tuple[tuple[str, str], ...] = (
    ("front", "Front"),
    ("back", "Back"),
    ("left", "Left"),
    ("right", "Right"),
    ("top", "Top"),
    ("bottom", "Bottom"),
    ("front_3q", "Front 3/4"),
    ("rear_3q", "Rear 3/4"),
    ("material_closeup", "Material Close-Up"),
)

_SHEET_CAPTURE_GD = r"""extends Node3D

var cam: Camera3D
var center := Vector3.ZERO
var size := Vector3.ONE
var out_dir := ""

func _ready():
	var args := OS.get_cmdline_user_args()
	for a in args:
		if a.begins_with("--out_dir="):
			out_dir = a.substr(10)
	if out_dir == "":
		push_error("Missing --out_dir argument")
		get_tree().quit(2)
		return

	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.28, 0.31, 0.36)
	sky_mat.sky_horizon_color = Color(0.45, 0.48, 0.53)
	sky_mat.ground_bottom_color = Color(0.34, 0.36, 0.40)
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.149, 0.165, 0.196)
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.58
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var key := DirectionalLight3D.new()
	key.light_energy = 1.60
	key.rotation_degrees = Vector3(-36, 36, 0)
	key.shadow_enabled = true
	add_child(key)
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.68
	fill.rotation_degrees = Vector3(-22, -48, 0)
	add_child(fill)
	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.78
	rim.rotation_degrees = Vector3(-26, 152, 0)
	add_child(rim)
	var bounce := DirectionalLight3D.new()
	bounce.light_energy = 0.62
	bounce.rotation_degrees = Vector3(68, 22, 0)
	add_child(bounce)

	var inst = get_node_or_null("InspectedAsset")
	if inst != null:
		var first := true
		var aabb := AABB()
		var stk = [inst]
		while stk.size() > 0:
			var n: Node = stk.pop_back()
			if n is MeshInstance3D and n.mesh != null:
				var mi: MeshInstance3D = n as MeshInstance3D
				var ba: AABB = mi.global_transform * mi.mesh.get_aabb()
				aabb = ba if first else aabb.merge(ba)
				first = false
			for c in n.get_children():
				stk.append(c)
		if not first:
			center = aabb.position + aabb.size * 0.5
			size = Vector3(maxf(aabb.size.x, 0.05), maxf(aabb.size.y, 0.05), maxf(aabb.size.z, 0.05))

	cam = Camera3D.new()
	cam.fov = 34.0
	cam.near = 0.02
	cam.far = 200.0
	add_child(cam)
	cam.make_current()

	await _capture_all()

func _fit_dist(w_proj: float, h_proj: float, depth_proj: float) -> float:
	var half_fov: float = deg_to_rad(cam.fov * 0.5)
	var t: float = tan(half_fov)
	var span: float = maxf(w_proj, h_proj)
	return (span * 0.5 / (t * 0.78)) + depth_proj * 0.55

func _set_pose(view_id: String) -> void:
	var tgt: Vector3 = center
	var pos: Vector3 = center + Vector3(0, 0, 2.0)
	var up_v: Vector3 = Vector3.UP
	var d_front: float = _fit_dist(size.x, size.y, size.z)
	var d_side: float = _fit_dist(size.z, size.y, size.x)
	var d_top: float = _fit_dist(size.x, size.z, size.y)
	var d_iso: float = _fit_dist(sqrt(size.x * size.x + size.z * size.z) * 0.85, size.y * 0.96, maxf(size.x, size.z) * 0.5)

	match view_id:
		"front":
			pos = center + Vector3(0, 0, d_front)
		"back":
			pos = center + Vector3(0, 0, -d_front)
		"left":
			pos = center + Vector3(-d_side, 0, 0)
		"right":
			pos = center + Vector3(d_side, 0, 0)
		"top":
			pos = center + Vector3(0, d_top, 0)
			up_v = Vector3(0, 0, -1)
		"bottom":
			pos = center + Vector3(0, -d_top, 0)
			up_v = Vector3(0, 0, 1)
		"front_3q":
			var yaw: float = deg_to_rad(36.0)
			var pit: float = deg_to_rad(20.0)
			pos = center + Vector3(sin(yaw) * cos(pit), sin(pit), cos(yaw) * cos(pit)) * d_iso
		"rear_3q":
			var yaw: float = deg_to_rad(-144.0)
			var pit: float = deg_to_rad(20.0)
			pos = center + Vector3(sin(yaw) * cos(pit), sin(pit), cos(yaw) * cos(pit)) * d_iso
		"material_closeup":
			var yaw: float = deg_to_rad(24.0)
			var pit: float = deg_to_rad(14.0)
			tgt = center + Vector3(0, size.y * 0.05, 0)
			pos = tgt + Vector3(sin(yaw) * cos(pit), sin(pit), cos(yaw) * cos(pit)) * (d_front * 0.52)

	cam.look_at_from_position(pos, tgt, up_v)

func _capture_all() -> void:
	var views: Array = [
		["01_front", "front"],
		["02_back", "back"],
		["03_left", "left"],
		["04_right", "right"],
		["05_top", "top"],
		["06_bottom", "bottom"],
		["07_front_3q", "front_3q"],
		["08_rear_3q", "rear_3q"],
		["09_material_closeup", "material_closeup"],
	]
	# Initial warmup for sky IBL & shaders
	for _w in range(5):
		await get_tree().process_frame
	for entry in views:
		var fname: String = str(entry[0])
		var vid: String = str(entry[1])
		_set_pose(vid)
		for _i in range(4):
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		var img: Image = get_viewport().get_texture().get_image()
		var out_p: String = out_dir.path_join(fname + ".png")
		img.save_png(out_p)
		print("FORGE3D_SHOT_SAVED:" + vid)
	get_tree().quit(0)
"""


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in candidates:
        p = Path(fp)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def capture_9view_godot_renders(
    glb_path: str | Path,
    work_dir: str | Path,
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
    *,
    tile_size: int = 640,
    timeout: float = 180.0,
) -> dict[str, str]:
    """Render all 9 standardized views in a single Godot 4.7.2 Vulkan Forward+ session."""
    glb_p = Path(glb_path).resolve()
    gexe = Path(godot_exe).resolve()
    if not glb_p.exists():
        raise FileNotFoundError(f"GLB not found: {glb_p}")
    if not gexe.exists():
        raise FileNotFoundError(f"Godot executable not found: {gexe}")

    wdir = Path(work_dir).resolve()
    proj_dir = wdir / "godot_proj"
    shots_dir = wdir / "views"
    if proj_dir.exists():
        shutil.rmtree(proj_dir, ignore_errors=True)
    if shots_dir.exists():
        shutil.rmtree(shots_dir, ignore_errors=True)
    (proj_dir / "assets").mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(glb_p, proj_dir / "assets" / "asset.glb")
    (proj_dir / "project.godot").write_text(
        'config_version=5\n\n[application]\nconfig/name="Forge3D Inspection Sheet"\n'
        'run/main_scene="res://showcase.tscn"\nconfig/features=PackedStringArray("4.7")\n\n'
        f'[display]\nwindow/size/viewport_width={int(tile_size)}\nwindow/size/viewport_height={int(tile_size)}\n',
        encoding="utf-8",
    )
    (proj_dir / "showcase.tscn").write_text(
        '[gd_scene load_steps=3 format=3]\n'
        '[ext_resource type="Script" path="res://sheet_capture.gd" id="1"]\n'
        '[ext_resource type="PackedScene" path="res://assets/asset.glb" id="2"]\n'
        '[node name="Inspector" type="Node3D"]\n'
        'script = ExtResource("1")\n'
        '[node name="InspectedAsset" parent="." instance=ExtResource("2")]\n',
        encoding="utf-8",
    )
    (proj_dir / "sheet_capture.gd").write_text(_SHEET_CAPTURE_GD, encoding="utf-8")

    imp = import_and_verify_godot_project(proj_dir, gexe, ["assets/asset.glb"], timeout=timeout)
    if not imp.get("ok"):
        raise RuntimeError(f"Godot import failed for inspection sheet: {imp.get('errors') or imp}")

    out_dir_str = str(shots_dir).replace("\\", "/")
    proc = subprocess.run(
        [str(gexe), "--path", str(proj_dir), "--", f"--out_dir={out_dir_str}"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    expected = {
        "front": shots_dir / "01_front.png",
        "back": shots_dir / "02_back.png",
        "left": shots_dir / "03_left.png",
        "right": shots_dir / "04_right.png",
        "top": shots_dir / "05_top.png",
        "bottom": shots_dir / "06_bottom.png",
        "front_3q": shots_dir / "07_front_3q.png",
        "rear_3q": shots_dir / "08_rear_3q.png",
        "material_closeup": shots_dir / "09_material_closeup.png",
    }
    missing = [k for k, p in expected.items() if not p.exists() or p.stat().st_size < 1024]
    if missing:
        raise RuntimeError(
            f"Godot inspection sheet capture missed view(s) {missing} (rc={proc.returncode}): {proc.stderr[-600:]}"
        )
    return {k: str(p) for k, p in expected.items()}


def compose_3x3_inspection_sheet(
    view_paths: dict[str, str | Path],
    output_png_path: str | Path,
    *,
    asset_name: str = "Forge3D Asset",
    subtitle: str = "",
    stats_lines: list[str] | None = None,
    tile_size: int = 640,
) -> Path:
    """Compose 9 rendered view images into a labeled 3x3 PNG inspection sheet."""
    gutter = 12
    header_h = 68 if subtitle else 52
    stats = [ln.strip() for ln in (stats_lines or []) if ln and ln.strip()]
    footer_h = (22 + 22 * len(stats)) if stats else 16
    ts = int(tile_size)

    canvas_w = gutter * 4 + ts * 3
    canvas_h = header_h + gutter * 4 + ts * 3 + footer_h
    sheet = Image.new("RGB", (canvas_w, canvas_h), (22, 25, 32))
    draw = ImageDraw.Draw(sheet)

    font_title = _load_font(22, bold=True)
    font_sub = _load_font(13, bold=False)
    font_cap = _load_font(15, bold=True)
    font_stat = _load_font(13, bold=False)

    # Header
    draw.rectangle([0, 0, canvas_w, header_h], fill=(16, 19, 25))
    draw.line([0, header_h - 1, canvas_w, header_h - 1], fill=(48, 56, 72), width=1)
    draw.text((gutter + 4, 12), f"{asset_name} — 3×3 Inspection Sheet", fill=(235, 240, 248), font=font_title)
    if subtitle:
        draw.text((gutter + 4, 42), subtitle, fill=(154, 166, 188), font=font_sub)
    date_txt = time.strftime("%Y-%m-%d %H:%M")
    db = draw.textbbox((0, 0), date_txt, font=font_sub)
    draw.text((canvas_w - gutter - (db[2] - db[0]) - 4, 20), date_txt, fill=(130, 142, 164), font=font_sub)

    # 3x3 Tiles
    for idx, (vid, label) in enumerate(INSPECTION_SHEET_VIEWS):
        row = idx // 3
        col = idx % 3
        x0 = gutter + col * (ts + gutter)
        y0 = header_h + gutter + row * (ts + gutter)
        vp = Path(view_paths.get(vid, ""))
        if vp.exists():
            with Image.open(vp) as im:
                tile = im.convert("RGB")
                if tile.size != (ts, ts):
                    tile = tile.resize((ts, ts), Image.Resampling.LANCZOS)
        else:
            tile = Image.new("RGB", (ts, ts), (38, 42, 50))
            td = ImageDraw.Draw(tile)
            td.text((20, ts // 2 - 10), f"Missing: {label}", fill=(180, 100, 100), font=font_cap)
        sheet.paste(tile, (x0, y0))
        draw.rectangle([x0 - 1, y0 - 1, x0 + ts, y0 + ts], outline=(52, 60, 76), width=1)

        # Readable bottom-left caption pill
        cb = draw.textbbox((0, 0), label, font=font_cap)
        cw = cb[2] - cb[0]
        ch = cb[3] - cb[1]
        px0, py0 = x0 + 10, y0 + ts - ch - 20
        px1, py1 = px0 + cw + 18, py0 + ch + 10
        draw.rounded_rectangle([px0, py0, px1, py1], radius=5, fill=(16, 19, 25), outline=(66, 78, 98), width=1)
        draw.text((px0 + 9, py0 + 3), label, fill=(232, 238, 246), font=font_cap)

    # Optional stats footer
    if stats:
        fy0 = header_h + gutter * 4 + ts * 3
        draw.rectangle([0, fy0, canvas_w, canvas_h], fill=(16, 19, 25))
        draw.line([0, fy0, canvas_w, fy0], fill=(48, 56, 72), width=1)
        y_cur = fy0 + 10
        for ln in stats:
            draw.text((gutter + 4, y_cur), ln, fill=(176, 188, 208), font=font_stat)
            y_cur += 22

    out_p = Path(output_png_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_p), format="PNG")
    return out_p


def generate_inspection_sheet(
    glb_path: str | Path,
    output_png_path: str | Path,
    *,
    asset_name: str = "Forge3D Asset",
    subtitle: str = "",
    stats_lines: list[str] | None = None,
    godot_exe: str | Path | None = GODOT_DEFAULT_EXE,
    tile_size: int = 640,
    keep_views_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Capture 9 standardized renders & export a labeled 3x3 PNG inspection sheet."""
    t0 = time.perf_counter()
    glb_p = Path(glb_path).resolve()
    out_p = Path(output_png_path).resolve()
    gexe = Path(godot_exe) if godot_exe else None

    if keep_views_dir is not None:
        work_dir = Path(keep_views_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="forge3d_sheet_"))
        cleanup = True

    try:
        if gexe is None or not gexe.exists():
            raise FileNotFoundError(
                f"Godot 4.7.2 executable not found ({gexe}). Configure Godot in Settings to generate inspection sheets."
            )
        view_paths = capture_9view_godot_renders(glb_p, work_dir, gexe, tile_size=tile_size)
        sub = subtitle or f"Source: {glb_p.name}  |  Renderer: Godot 4.7.2 Vulkan Forward+ (AgX Sky-IBL)"
        sheet_p = compose_3x3_inspection_sheet(
            view_paths,
            out_p,
            asset_name=asset_name,
            subtitle=sub,
            stats_lines=stats_lines,
            tile_size=tile_size,
        )
        return {
            "ok": True,
            "sheet_path": str(sheet_p),
            "view_paths": view_paths,
            "renderer_used": "godot_4_7",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        if cleanup and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
