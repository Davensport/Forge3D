"""Unified evaluation harness extension for Milestone R2-B: V1 / V3 / V5 Regional Fusion.

Produces 4 compact, high-resolution comparison sheets under `H:\\Forge3D\\Evaluation\\<tag>\\`:
  1. `01_r2b_face_eyes_nostrils_horns.png` — Original head ref + Front face, L/R 3/4 face,
     eye & nostril macro, horn & scale detail across V1, V3, V5.
  2. `02_r2b_body_armor_rear_elevated_gameplay.png` — Original body ref + Armor Front/Left,
     Full Front, Rear 3/4, Elevated 3/4, Gameplay distance across V1, V3, V5.
  3. `03_r2b_godot_and_alternate_lighting.png` — Actual Godot 4.7.2 Vulkan Forward+ renders
     (Neutral Studio Front, 3/4, Rear 3/4, Gameplay) + Warm Outdoor + Rotated Key Light across V1, V3, V5.
  4. `04_r2b_regional_contribution_and_perf.png` — V5 regional contribution UV map + 3D rendered
     regional contribution overlay (Front, Left 3/4, Back) + MV-Adapter opt parity strip.

Also builds and verifies `H:\\Forge3D\\GodotShowcase_R2B\\` with auto-import launchers.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE, build_r2b_comparison_showcase
from forge3d.evaluation.harness import (
    EVAL_ROOT_DEFAULT,
    PROJECTS,
    _compute_masked_ssim,
    _find_ref,
    _load_font,
    _measure_foreground_brightness,
    _render_bl,
    _snapshot_immutable_hashes,
)
from forge3d.evaluation.r2_drake_eval import _make_grid_sheet
from forge3d.texturing.godot_smoke import render_godot_pbr_screenshots, run_godot_headless_import_smoke

DRAKE_PROJ = PROJECTS["drake"]
SHOWCASE_R2B_DIR = Path(r"H:\Forge3D\GodotShowcase_R2B")

_R2B_ALT_LIGHT_GD = r"""extends Node3D

var cfg = {}
var idx = 0
var wait = 0
var cam: Camera3D
var key_light: DirectionalLight3D
var we: WorldEnvironment
var target = Vector3.ZERO
var dist = 2.0
var shots = []

func _ready():
	var f = FileAccess.open("res://alt_cfg.json", FileAccess.READ)
	cfg = JSON.parse_string(f.get_as_text())
	f.close()
	shots = cfg["shots"]
	get_window().size = Vector2i(int(cfg["resolution"]), int(cfg["resolution"]))

	we = WorldEnvironment.new()
	var env = Environment.new()
	var sky = Sky.new()
	sky.sky_material = ProceduralSkyMaterial.new()
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_sky_contribution = 1.0
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	we.environment = env
	add_child(we)

	key_light = DirectionalLight3D.new()
	key_light.shadow_enabled = true
	add_child(key_light)

	var fill = DirectionalLight3D.new()
	fill.rotation_degrees = Vector3(-28, -45, 0)
	fill.light_energy = 0.34
	fill.light_color = Color(0.92, 0.96, 1.0)
	add_child(fill)

	var packed = ResourceLoader.load("res://asset.glb")
	var inst = packed.instantiate()
	add_child(inst)

	var first = true
	var aabb = AABB()
	var stk = [inst]
	while stk.size() > 0:
		var nd = stk.pop_back()
		if nd is MeshInstance3D:
			var mi = nd as MeshInstance3D
			if mi.mesh != null:
				var ba = mi.global_transform * mi.mesh.get_aabb()
				if first:
					aabb = ba; first = false
				else:
					aabb = aabb.merge(ba)
		for ch in nd.get_children():
			stk.append(ch)
	target = aabb.position + aabb.size * 0.5
	var extent = max(aabb.size.x, max(aabb.size.y, aabb.size.z))
	dist = extent * 2.05

	cam = Camera3D.new()
	cam.fov = 34.0
	cam.near = 0.02
	cam.far = dist * 20.0
	add_child(cam)
	cam.make_current()
	_apply_shot(shots[0])

func _apply_shot(s):
	var env = we.environment
	var sky_mat = env.sky.sky_material as ProceduralSkyMaterial
	if s["mode"] == "outdoor":
		env.background_mode = Environment.BG_SKY
		sky_mat.sky_top_color = Color(0.24, 0.45, 0.78, 1.0)
		sky_mat.sky_horizon_color = Color(0.76, 0.84, 0.94, 1.0)
		sky_mat.ground_horizon_color = Color(0.46, 0.44, 0.39, 1.0)
		sky_mat.ground_bottom_color = Color(0.22, 0.21, 0.18, 1.0)
		env.ambient_light_energy = 0.62
		env.tonemap_exposure = 0.88
		key_light.light_color = Color(1.0, 0.96, 0.88)
		key_light.light_energy = 1.55
		key_light.rotation_degrees = Vector3(-42.0, float(s["key_yaw"]), 0.0)
	else:
		env.background_mode = Environment.BG_COLOR
		env.background_color = Color(0.227, 0.243, 0.275, 1.0)
		sky_mat.sky_top_color = Color(0.42, 0.44, 0.48, 1.0)
		sky_mat.sky_horizon_color = Color(0.52, 0.54, 0.58, 1.0)
		sky_mat.ground_horizon_color = Color(0.34, 0.36, 0.40, 1.0)
		sky_mat.ground_bottom_color = Color(0.24, 0.26, 0.29, 1.0)
		env.ambient_light_energy = 0.48
		env.tonemap_exposure = 0.76
		key_light.light_color = Color(1.0, 0.99, 0.98)
		key_light.light_energy = 1.08
		key_light.rotation_degrees = Vector3(-34.0, float(s["key_yaw"]), 0.0)
	var d = dist * float(s.get("dist_scale", 1.0))
	var yaw = float(s.get("cam_yaw_rad", 0.35))
	var t = target + Vector3(0.0, float(s.get("target_y_frac", 0.0)) * dist, 0.0)
	cam.look_at_from_position(t + Vector3(sin(yaw) * d, d * 0.14, cos(yaw) * d), t, Vector3.UP)

func _process(_delta):
	wait += 1
	if wait < 6:
		return
	var img = get_viewport().get_texture().get_image()
	img.save_png(cfg["out_dir"] + "/" + shots[idx]["name"] + ".png")
	idx += 1
	if idx >= shots.size():
		get_tree().quit(0)
		return
	wait = 0
	_apply_shot(shots[idx])
"""


def _render_godot_alt_lighting(glb_path: Path, godot_exe: Path, out_dir: Path, resolution: int = 640) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = [
        {"name": "outdoor_3q", "mode": "outdoor", "key_yaw": 42.0, "cam_yaw_rad": 0.45, "dist_scale": 1.0},
        {"name": "rot_key_face", "mode": "studio", "key_yaw": -65.0, "cam_yaw_rad": 0.18, "dist_scale": 0.40, "target_y_frac": 0.18},
    ]
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="forge3d_r2b_alt_") as tmp:
        tdir = Path(tmp)
        (tdir / "project.godot").write_text(
            f"[application]\nconfig/name=\"AltShot\"\nrun/main_scene=\"res://main.tscn\"\nconfig/features=PackedStringArray(\"4.7\")\n"
            f"[display]\nwindow/size/viewport_width={resolution}\nwindow/size/viewport_height={resolution}\n",
            encoding="utf-8",
        )
        (tdir / "main.tscn").write_text(
            "[gd_scene load_steps=2 format=3]\n[ext_resource type=\"Script\" path=\"res://main.gd\" id=\"1\"]\n[node name=\"Main\" type=\"Node3D\"]\nscript = ExtResource(\"1\")\n",
            encoding="utf-8",
        )
        (tdir / "main.gd").write_text(_R2B_ALT_LIGHT_GD, encoding="utf-8")
        (tdir / "alt_cfg.json").write_text(
            json.dumps({"out_dir": str(out_dir).replace("\\", "/"), "resolution": resolution, "shots": shots}, indent=2),
            encoding="utf-8",
        )
        shutil.copy2(glb_path, tdir / "asset.glb")
        subprocess.run([str(godot_exe), "--headless", "--path", str(tdir), "--import", "--quit"], capture_output=True, timeout=120, creationflags=cflags)
        subprocess.run([str(godot_exe), "--path", str(tdir), "--rendering-driver", "vulkan", "--position", "-2000,-2000"], capture_output=True, timeout=120, creationflags=cflags)
    return {s["name"]: str(out_dir / f"{s['name']}.png") for s in shots if (out_dir / f"{s['name']}.png").exists()}


def run_r2b_drake_evaluation(
    *,
    tag: str = "r2b_v01",
    eval_root: Path = EVAL_ROOT_DEFAULT,
    godot_exe: Path = GODOT_DEFAULT_EXE,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    eval_dir = eval_root / tag
    sheets_dir = eval_dir / "sheets"
    ren_dir = eval_dir / "renders"
    gd_dir = eval_dir / "godot_shots"
    for d in (sheets_dir, ren_dir, gd_dir):
        d.mkdir(parents=True, exist_ok=True)

    pre_hashes = _snapshot_immutable_hashes()
    # Also snapshot prior R2-A exports to prove complete immutability
    r2a_v3_glb = DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V3.glb"
    r2a_showcase = Path(r"H:\Forge3D\GodotShowcase_R2\candidates.json")
    from forge3d.refinement.sandbox import compute_file_sha256
    for ep in (r2a_v3_glb, r2a_showcase):
        if ep.exists():
            pre_hashes[str(ep)] = compute_file_sha256(ep)

    uv_glb = DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"
    bake_m = json.loads((DRAKE_PROJ / r"textures\phase5a2_1_v01\bakes_clean_4k\bake_clean_manifest.json").read_text(encoding="utf-8"))
    nrm_clean = bake_m["components"][0]["maps"]["normal_tangent"]

    refs = {
        "front": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Front.png"),
        "back": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Back.png"),
        "left": _find_ref(DRAKE_PROJ, "references/originals", "*_Drake_Left.png"),
        "head_front": _find_ref(DRAKE_PROJ, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Front.png"),
        "head_left": _find_ref(DRAKE_PROJ, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Left.png"),
        "head_right": _find_ref(DRAKE_PROJ, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Right.png"),
    }

    variants = [
        ("V1", "V1 — R1 Ref Projection", DRAKE_PROJ / r"exports\r1_v01\Drake_C2_70k_PBR_4K_r1_v01.glb", DRAKE_PROJ / r"textures\r1_v01\drake_70k_4k"),
        ("V3", "V3 — MV-Adapter Base", DRAKE_PROJ / r"exports\r2_v01\Drake_C2_70k_PBR_4K_r2_V3.glb", DRAKE_PROJ / r"textures\r2_v01\V3_mvadapter"),
        ("V5", "V5 — AI-First Regional Fusion", DRAKE_PROJ / r"exports\r2b_v01\Drake_C2_70k_PBR_4K_r2b_V5.glb", DRAKE_PROJ / r"textures\r2b_v01\V5_regional_fusion"),
    ]

    full_views = ["front", "back", "left", "right", "front_left_3q", "rear_left_3q", "elevated_3q", "gameplay_distance"]
    closeups = [
        {"name": "face", "bbox_min": [-0.30, -0.82, 0.56], "bbox_max": [0.30, -0.22, 1.18], "views": ["front", "front_left_3q", "front_right_3q"], "margin": 1.22},
        {"name": "eyes_nostrils", "bbox_min": [-0.19, -0.80, 0.66], "bbox_max": [0.19, -0.46, 0.96], "views": ["front"], "margin": 1.16},
        {"name": "horns_scales", "bbox_min": [-0.34, -0.78, 0.62], "bbox_max": [0.34, -0.02, 1.28], "views": ["left", "front_left_3q"], "margin": 1.22},
        {"name": "armor", "bbox_min": [-0.08, -0.46, 0.14], "bbox_max": [0.62, 0.30, 0.68], "views": ["front", "left"], "margin": 1.22},
    ]

    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    bl_renders: dict[str, dict[str, str]] = {}
    fbmin = None
    fbmax = None
    contrib_renders: dict[str, str] = {}
    try:
        for vid, _lbl, _glb, tdir in variants:
            print(f"  [Blender] Rendering {vid}...", flush=True)
            res = _render_bl(
                bridge, uv_glb, ren_dir / vid, "pbr_shaded", full_views, 768,
                prefix=vid, bc=str(tdir / "base_color.png"), nrm=nrm_clean, orm=str(tdir / "orm.png"),
                normal_strength=0.82, ao_preview_strength=0.0, specular_ior_level=0.44,
                closeups=closeups, fmin=fbmin, fmax=fbmax, swatches=True,
            )
            if fbmin is None:
                fbmin, fbmax = res["bbox_min"], res["bbox_max"]
            bl_renders[vid] = res["renders"]

        v5_contrib_uv = DRAKE_PROJ / r"textures\r2b_v01\V5_regional_fusion\regional_contribution.png"
        if v5_contrib_uv.exists():
            print("  [Blender] Rendering V5 3D Regional Contribution Overlay...", flush=True)
            co = _render_bl(
                bridge, uv_glb, ren_dir / "V5_contrib_overlay", "texture_overlay",
                ["front", "front_left_3q", "back"], 640, prefix="C", ov=str(v5_contrib_uv),
                fmin=fbmin, fmax=fbmax,
            )
            contrib_renders = co["renders"]
    finally:
        bridge.disconnect(graceful=True)

    # Godot 4.7.2 standard + alternate outdoor/rotated-key lighting renders
    gd_data: dict[str, dict[str, Any]] = {}
    gd_views = [{"name": "front"}, {"name": "front_left_3q"}, {"name": "rear_left_3q"}, {"name": "gameplay_distance"}]
    for vid, _lbl, glb_p, _tdir in variants:
        print(f"  [Godot 4.7.2] {vid} studio + outdoor + rotated key light...", flush=True)
        gv = run_godot_headless_import_smoke(glb_p, godot_exe, expected_components=["Assembled_head"])
        shots = render_godot_pbr_screenshots(
            glb_p, godot_exe, gd_dir / vid,
            views=gd_views, resolution=704, neutral_calibrated=True, include_calibration_swatches=True,
        )
        alt_shots = _render_godot_alt_lighting(glb_p, godot_exe, gd_dir / f"{vid}_alt", resolution=704)
        gd_data[vid] = {"import": gv.model_dump(mode="json"), "shots": shots, "alt": alt_shots}

    # Build 4 Compact High-Resolution Comparison Sheets
    s1_rows = [
        ("Head Ref", [
            ("Front Ref", refs["head_front"]),
            ("Left Ref", refs["head_left"]),
            ("Right Ref", refs["head_right"]),
            ("Eye/Nose Ref", refs["head_front"]),
            ("Horns Ref", refs["head_left"]),
        ])
    ]
    for vid, _lbl, _, _ in variants:
        r = bl_renders[vid]
        s1_rows.append((vid, [
            ("Front Face", r["cu_face_front"]),
            ("Front-Left 3/4", r["cu_face_front_left_3q"]),
            ("Front-Right 3/4", r["cu_face_front_right_3q"]),
            ("Eyes & Nostrils", r["cu_eyes_nostrils_front"]),
            ("Horns & Scales", r["cu_horns_scales_left"]),
        ]))
    s1 = _make_grid_sheet(
        s1_rows, sheets_dir / "01_r2b_face_eyes_nostrils_horns.png", tile=360,
        title="R2-B Sheet 01 — V1 vs V3 vs V5: Face, Eyes, Nostrils, Horns & Scales (Identical Camera & Lighting)",
    )

    s2_rows = [
        ("Body Ref", [
            ("Front Ref", refs["front"]),
            ("Left Ref", refs["left"]),
            ("Front Ref", refs["front"]),
            ("Back Ref", refs["back"]),
            ("Left Ref", refs["left"]),
            ("Front Ref", refs["front"]),
        ])
    ]
    for vid, _lbl, _, _ in variants:
        r = bl_renders[vid]
        s2_rows.append((vid, [
            ("Armor Front", r["cu_armor_front"]),
            ("Armor Left", r["cu_armor_left"]),
            ("Full Front", r["front"]),
            ("Rear 3/4", r["rear_left_3q"]),
            ("Elevated 3/4", r["elevated_3q"]),
            ("Gameplay Dist", r["gameplay_distance"]),
        ]))
    s2 = _make_grid_sheet(
        s2_rows, sheets_dir / "02_r2b_body_armor_rear_elevated_gameplay.png", tile=310,
        title="R2-B Sheet 02 — V1 vs V3 vs V5: Armor, Full Body, Rear, Elevated & Gameplay Distance",
    )

    s3_rows = []
    for vid, _lbl, _, _ in variants:
        gs = gd_data[vid]["shots"].get("screenshots", {})
        ga = gd_data[vid]["alt"]
        s3_rows.append((vid, [
            ("Godot Front", gs.get("front", "")),
            ("Godot 3/4", gs.get("front_left_3q", "")),
            ("Godot Rear 3/4", gs.get("rear_left_3q", "")),
            ("Godot Gameplay", gs.get("gameplay_distance", "")),
            ("Outdoor Light", ga.get("outdoor_3q", "")),
            ("Rot Key Face", ga.get("rot_key_face", "")),
        ]))
    s3 = _make_grid_sheet(
        s3_rows, sheets_dir / "03_r2b_godot_and_alternate_lighting.png", tile=310,
        title="R2-B Sheet 03 — Actual Godot 4.7.2 Renders, Outdoor Daylight & Rotated Key Light",
    )

    v5_contrib_uv = DRAKE_PROJ / r"textures\r2b_v01\V5_regional_fusion\regional_contribution.png"
    opt_strip = DRAKE_PROJ / r"textures\r2b_v01\_opt_bench\opt_parity_strip.png"
    s4_rows = [
        ("V5 Contrib", [
            ("UV Contrib Map", v5_contrib_uv),
            ("3D Front Overlay", contrib_renders.get("front", "")),
            ("3D Left 3/4", contrib_renders.get("front_left_3q", "")),
            ("3D Back (100% V3)", contrib_renders.get("back", "")),
        ])
    ]
    s4 = _make_grid_sheet(
        s4_rows, sheets_dir / "04_r2b_regional_contribution_overlay.png", tile=380,
        title="R2-B Sheet 04 — V5 Regional Contribution (Slate=V3, Cyan=HF Detail, Green=Core, Gold=Accent, Red=Metal Lock)",
    )

    # Quantitative metrics
    metrics: dict[str, Any] = {}
    for vid, lbl, glb_p, _ in variants:
        bl_f = bl_renders[vid]["front"]
        gd_f = gd_data[vid]["shots"].get("screenshots", {}).get("front", "")
        b_br = _measure_foreground_brightness(bl_f)
        g_br = _measure_foreground_brightness(gd_f) if gd_f else {}
        metrics[vid] = {
            "label": lbl,
            "glb_mib": round(glb_p.stat().st_size / (1024**2), 2),
            "ssim_front_vs_ref": _compute_masked_ssim(refs["front"], bl_f),
            "ssim_face_vs_ref": _compute_masked_ssim(refs["head_front"], bl_renders[vid]["cu_face_front"]),
            "blender_fg_luma": b_br.get("fg_luma_mean"),
            "godot_fg_luma": g_br.get("fg_luma_mean"),
            "fg_luma_delta": round(abs(b_br.get("fg_luma_mean", 0) - g_br.get("fg_luma_mean", 0)), 1) if g_br else None,
            "godot_import_ok": bool(gd_data[vid]["import"].get("godot_engine_import_ok")),
            "godot_errors": gd_data[vid]["import"].get("godot_errors", []) + gd_data[vid]["shots"].get("errors", []),
        }

    # Build interactive GodotShowcase_R2B
    showcase_res = build_r2b_comparison_showcase(
        SHOWCASE_R2B_DIR,
        [
            {"label": "V1 — R1 Ref Projection", "file_stem": "V1_R1_RefProjection", "glb_path": str(variants[0][2])},
            {"label": "V3 — MV-Adapter Base", "file_stem": "V3_MVAdapter_Base", "glb_path": str(variants[1][2])},
            {"label": "V5 — AI-First Regional Fusion", "file_stem": "V5_Regional_Fusion", "glb_path": str(variants[2][2])},
        ],
        godot_exe,
    )

    v5_meta_p = DRAKE_PROJ / r"textures\r2b_v01\V5_regional_fusion\v5_meta.json"
    opt_meta_p = DRAKE_PROJ / r"textures\r2b_v01\_opt_bench\opt_benchmark_report.json"

    post_hashes = _snapshot_immutable_hashes()
    for ep in (r2a_v3_glb, r2a_showcase):
        if ep.exists():
            post_hashes[str(ep)] = compute_file_sha256(ep)

    summary = {
        "tag": tag,
        "sheets": {
            "01_face_eyes_nostrils_horns": str(s1),
            "02_body_armor_rear_elevated_gameplay": str(s2),
            "03_godot_and_alternate_lighting": str(s3),
            "04_regional_contribution_overlay": str(s4),
            "opt_parity_strip": str(opt_strip) if opt_strip.exists() else "",
        },
        "metrics": metrics,
        "v5_fusion_shares_pct": json.loads(v5_meta_p.read_text(encoding="utf-8"))["fusion_result"]["shares_pct"] if v5_meta_p.exists() else {},
        "mvadapter_opt_benchmark": json.loads(opt_meta_p.read_text(encoding="utf-8")) if opt_meta_p.exists() else {},
        "showcase_r2b": showcase_res,
        "immutable_hashes_intact": (pre_hashes == post_hashes),
        "immutable_checked_count": len(pre_hashes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (eval_dir / f"eval_metrics_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R2-B Eval] DONE in {summary['elapsed_seconds']}s | immutable_intact={summary['immutable_hashes_intact']} | showcase_ok={showcase_res['import_verification'].get('ok')}", flush=True)
    return summary
