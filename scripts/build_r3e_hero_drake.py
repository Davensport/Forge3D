"""R3-E Complete Hero Drake assembly, 4K V5 texturing, unified CharacterRig & GodotShowcase_R3E."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forge3d.anatomy.extremity_landmarks import build_extremity_plan
from forge3d.anatomy.hero_assembly import assemble_complete_character
from forge3d.anatomy.landmarks import _load_verts_blender_zup, _measure_upper_lower_width_profiles, extract_local_head_frame
from forge3d.anatomy.schemas import FacialAnatomyPlan
from forge3d.anatomy.topology import TriangleBudgetProfile
from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.evaluation.godot_showcase import (
    GODOT_DEFAULT_EXE,
    import_and_verify_godot_project,
    write_windows_showcase_launcher,
)


_SHOWCASE_GD = r"""extends Node3D

var cam: Camera3D
var target := Vector3(0.0, 0.05, 0.0)
var dist := 3.1
var yaw := 0.25
var pitch := -0.06
var dragging := false
var anim_player: AnimationPlayer = null
var anim_names: PackedStringArray = PackedStringArray()
var anim_idx := 0
var wire_on := false
var light_yaw := 0.0
var key_light: DirectionalLight3D
var hud: Label
var inst: Node3D
var orig_mats := {}

const PRESETS = {
	"full": {"t": Vector3(0.0, 0.14, 0.0), "d": 3.95, "y": 0.22, "p": -0.05},
	"face": {"t": Vector3(0.0, 0.78, 0.66), "d": 0.92, "y": 0.28, "p": -0.04},
	"eyes": {"t": Vector3(0.09, 0.82, 0.69), "d": 0.34, "y": 0.36, "p": -0.02},
	"mouth": {"t": Vector3(0.0, 0.71, 0.66), "d": 0.78, "y": 0.38, "p": -0.04},
	"hands": {"t": Vector3(0.64, -0.40, 0.52), "d": 0.62, "y": 0.45, "p": -0.06},
	"feet": {"t": Vector3(0.32, -0.78, 0.36), "d": 0.76, "y": 0.35, "p": -0.22},
	"neck": {"t": Vector3(0.0, 0.56, 0.42), "d": 1.05, "y": 0.78, "p": -0.05},
}

func _ready():
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.34, 0.38, 0.44)
	sky_mat.sky_horizon_color = Color(0.50, 0.53, 0.58)
	sky_mat.ground_bottom_color = Color(0.18, 0.20, 0.24)
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.16, 0.18, 0.22)
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.52
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.85
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	key_light = DirectionalLight3D.new()
	key_light.light_energy = 1.45
	key_light.rotation_degrees = Vector3(-34, 34, 0)
	key_light.shadow_enabled = true
	add_child(key_light)
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.58
	fill.rotation_degrees = Vector3(-26, -48, 0)
	add_child(fill)
	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.72
	rim.rotation_degrees = Vector3(-24, 152, 0)
	add_child(rim)

	inst = get_node_or_null("HeroDrake")
	if inst == null:
		var packed = ResourceLoader.load("res://assets/Drake_Hero_R3E.glb")
		inst = packed.instantiate()
		add_child(inst)
	var stk = [inst]
	while stk.size() > 0:
		var n = stk.pop_back()
		if n is AnimationPlayer and anim_player == null:
			anim_player = n
			anim_names = anim_player.get_animation_list()
		if n is MeshInstance3D and n.mesh != null:
			for si in range(n.mesh.get_surface_count()):
				orig_mats[str(n.get_path()) + ":" + str(si)] = n.get_active_material(si)
		for c in n.get_children():
			stk.append(c)

	cam = Camera3D.new()
	cam.fov = 34.0
	add_child(cam)
	cam.make_current()
	_apply_preset("full")

	var canvas := CanvasLayer.new()
	add_child(canvas)
	hud = Label.new()
	hud.position = Vector2(14, 10)
	hud.text = _hud_text()
	canvas.add_child(hud)

	# Auto-capture verification shots when launched with --verify-shots
	if "--verify-shots" in OS.get_cmdline_user_args():
		_run_verify_shots()

func _hud_text() -> String:
	var a := "none"
	if anim_names.size() > 0:
		a = str(anim_names[anim_idx]) + " (" + str(anim_idx + 1) + "/" + str(anim_names.size()) + ")"
	return "Forge3D R3-E Hero Drake | [1]Full [2]Face [3]Eyes [4]Mouth [5]Hands [6]Feet [7]Neck | [W]Wire [Space]Next Exported Anim: " + a

func _apply_preset(key: String):
	var p = PRESETS[key]
	target = p["t"]; dist = p["d"]; yaw = p["y"]; pitch = p["p"]
	_update_cam()

func _update_cam():
	var pos := target + Vector3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)) * dist
	cam.look_at_from_position(pos, target, Vector3.UP)

func _play_named(sub: String):
	if anim_player == null:
		return
	for i in range(anim_names.size()):
		if str(anim_names[i]).contains(sub):
			anim_idx = i
			anim_player.play(anim_names[i])
			anim_player.seek(0.0, true)
			hud.text = _hud_text()
			return

func _run_verify_shots():
	var out_dir := ProjectSettings.globalize_path("res://_verify_shots")
	DirAccess.make_dir_recursive_absolute(out_dir)
	var jobs = [
		["godot_r3e_full.png", "full", "00_Neutral"],
		["godot_r3e_face.png", "face", "00_Neutral"],
		["godot_r3e_roar.png", "mouth", "08_Mouth_Roar"],
		["godot_r3e_hands_grip.png", "hands", "Ext_04_Closed_Grip"],
		["godot_r3e_feet.png", "feet", "Ext_00_Neutral"],
		["godot_r3e_neck.png", "neck", "00_Neutral"],
	]
	for j in jobs:
		_apply_preset(j[1])
		_play_named(j[2])
		for _f in range(6):
			await get_tree().process_frame
		var img = get_viewport().get_texture().get_image()
		img.save_png(out_dir + "/" + j[0])
		print("FORGE3D_R3E_SHOT:" + j[0])
	get_tree().quit(0)

func _unhandled_input(ev):
	if ev is InputEventMouseButton:
		if ev.button_index == MOUSE_BUTTON_LEFT:
			dragging = ev.pressed
		elif ev.button_index == MOUSE_BUTTON_WHEEL_UP:
			dist = max(0.22, dist * 0.88); _update_cam()
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			dist = min(15.0, dist * 1.14); _update_cam()
	elif ev is InputEventMouseMotion and dragging:
		yaw -= ev.relative.x * 0.008
		pitch = clamp(pitch - ev.relative.y * 0.008, -1.2, 1.2)
		_update_cam()
	elif ev is InputEventKey and ev.pressed:
		match ev.keycode:
			KEY_1: _apply_preset("full")
			KEY_2: _apply_preset("face")
			KEY_3: _apply_preset("eyes")
			KEY_4: _apply_preset("mouth")
			KEY_5: _apply_preset("hands")
			KEY_6: _apply_preset("feet")
			KEY_7: _apply_preset("neck")
			KEY_SPACE:
				if anim_player != null and anim_names.size() > 0:
					anim_idx = (anim_idx + 1) % anim_names.size()
					anim_player.play(anim_names[anim_idx])
					hud.text = _hud_text()
			KEY_W:
				wire_on = not wire_on
				RenderingServer.set_debug_generate_wireframes(wire_on)
				get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if wire_on else Viewport.DEBUG_DRAW_DISABLED
"""


def main() -> int:
    t0 = time.perf_counter()
    hero_dir = Path(r"H:\Forge3D\Projects\Drake_C2_Master\r3e_hero_v01")
    hero_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir = Path(r"H:\Forge3D\GodotShowcase_R3E")
    showcase_dir.mkdir(parents=True, exist_ok=True)

    hi_src = Path(r"H:\Forge3D\Projects\Drake_C2_Master\r3b_v01\drake_r3b_highres_repaired_R2.glb")
    v5_glb = Path(r"H:\Forge3D\GodotShowcase_R2B\assets\V5_Regional_Fusion.glb")
    plan_src = json.loads(Path(r"H:\Forge3D\Projects\Drake_C2_Master\r3b_v01\drake_r3b_anatomy_plan.json").read_text(encoding="utf-8"))

    # Measure upper/lower jaw width profiles directly from real high-res master
    vb, _ = _load_verts_blender_zup(hi_src)
    hf = extract_local_head_frame(
        hi_src,
        cut_plane_origin=plan_src["head_frame"]["cut_plane_origin_bl"],
        cut_plane_normal=plan_src["head_frame"]["cut_plane_normal_bl"],
    )
    up_prof, lo_prof = _measure_upper_lower_width_profiles(vb, hf, plan_src["jaw_spec"]["mouth_seam_points_yz"], band_half_h=0.036)
    plan_src["eye_spec"]["eyelid_thickness_ratio"] = 0.085
    plan_src["eye_spec"]["eyelid_recess_inset_ratio"] = 0.09
    plan_src["eye_spec"]["eyelid_uv_transfer_enabled"] = True
    plan_src["eye_spec"]["socket_recess_depth_ratio"] = 1.08
    plan_src["eye_spec"]["upper_eyelid_coverage"] = 0.28
    plan_src["eye_spec"]["lower_eyelid_coverage"] = 0.22
    plan_src["jaw_spec"]["slit_half_height_m"] = 0.0012
    plan_src["jaw_spec"]["lip_wall_thickness_m"] = 0.016
    plan_src["jaw_spec"]["lip_roll_inset_m"] = 0.0034
    plan_src["jaw_spec"]["inner_cheek_membrane_enabled"] = True
    plan_src["jaw_spec"]["jaw_open_roar_deg"] = 30.0
    plan_src["jaw_spec"]["jaw_corner_blend_radius"] = 0.068
    plan_src["jaw_spec"]["upper_mouth_width_profile"] = up_prof
    plan_src["jaw_spec"]["lower_mouth_width_profile"] = lo_prof
    plan_src["internal_spec"]["upper_tooth_count"] = 16
    plan_src["internal_spec"]["lower_tooth_count"] = 14
    plan_src["internal_spec"]["tooth_length_m"] = 0.025
    plan_src["internal_spec"]["tooth_radius_m"] = 0.0062
    plan_src["internal_spec"]["tooth_inward_curve"] = 0.26
    plan_src["internal_spec"]["gum_rgb"] = [92, 34, 36]
    plan_src["internal_spec"]["tongue_length_m"] = 0.215
    plan_src["internal_spec"]["tongue_width_m"] = 0.072
    plan_src["internal_spec"]["tongue_thickness_m"] = 0.032
    f_plan = FacialAnatomyPlan.model_validate(plan_src)

    e_plan = build_extremity_plan(
        hi_src,
        AssetCategory.CREATURE,
        asset_name="Drake_Hero_R3E",
        skin_rgb=[60, 80, 98],
        palm_pad_rgb=[112, 100, 88],
        claw_rgb=[220, 206, 174],
    )
    budget = TriangleBudgetProfile(
        asset_category=AssetCategory.CREATURE,
        art_style="stylized_realistic",
        intended_use="hero_character",
        target_total_triangles=92000,
    )

    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("Blender 5.2 not found.")
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        rep = assemble_complete_character(
            bridge,
            asset_name="Drake_Hero_R3E",
            highres_source_glb=hi_src,
            v5_textured_glb=v5_glb,
            facial_plan=f_plan,
            extremity_plan=e_plan,
            budget_profile=budget,
            output_dir=hero_dir,
            neck_seam_origin_bl=[0.0, -0.46, 0.565],
            neck_seam_normal_bl=[0.0, -0.27564, 0.96126],
            neck_protected_aabbs_bl=[
                {"min_bl": [0.18, -0.60, 0.22], "max_bl": [0.85, 0.55, 0.72]},  # left copper pauldron
                {"min_bl": [-0.55, -0.88, 0.58], "max_bl": [0.55, -0.25, 1.20]},  # head & chin
            ],
            texture_resolution=4096,
            eye_texture_size=512,
        )
        print("Hero R3-E report:", json.dumps({
            "effective_texture_resolution": rep["effective_texture_resolution"],
            "elapsed_seconds": rep["elapsed_seconds"],
            "triangle_accounting": rep.get("triangle_accounting"),
            "attach": rep["stages"].get("attach_extremities"),
            "neck_seam": rep["stages"].get("neck_seam_repair"),
        }, indent=2))
    finally:
        if hasattr(bridge, "process_manager"):
            bridge.process_manager.stop()

    # Build GodotShowcase_R3E
    hero_glb = Path(rep["hero_glb"])
    assets_d = showcase_dir / "assets"
    assets_d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hero_glb, assets_d / "Drake_Hero_R3E.glb")
    (showcase_dir / "project.godot").write_text(
        'config_version=5\n\n[application]\nconfig/name="Forge3D R3-E Hero Drake"\nrun/main_scene="res://showcase.tscn"\nconfig/features=PackedStringArray("4.7")\n\n[display]\nwindow/size/viewport_width=1280\nwindow/size/viewport_height=800\n',
        encoding="utf-8",
    )
    (showcase_dir / "showcase.tscn").write_text(
        '[gd_scene load_steps=3 format=3]\n'
        '[ext_resource type="Script" path="res://r3e_showcase.gd" id="1"]\n'
        '[ext_resource type="PackedScene" path="res://assets/Drake_Hero_R3E.glb" id="2"]\n'
        '[node name="Showcase" type="Node3D"]\n'
        'script = ExtResource("1")\n'
        '[node name="HeroDrake" parent="." instance=ExtResource("2")]\n',
        encoding="utf-8",
    )
    (showcase_dir / "r3e_showcase.gd").write_text(_SHOWCASE_GD, encoding="utf-8")

    write_windows_showcase_launcher(
        showcase_dir,
        GODOT_DEFAULT_EXE,
        base_name="Launch_R3E_Showcase",
        title="Forge3D R3-E - Hero Drake Showcase",
    )
    imp = import_and_verify_godot_project(showcase_dir, GODOT_DEFAULT_EXE, ["assets/Drake_Hero_R3E.glb"])
    print("GodotShowcase_R3E import:", json.dumps(imp, indent=2))

    # Capture real Vulkan Forward+ shots from GodotShowcase_R3E
    ren = subprocess.run(
        [str(GODOT_DEFAULT_EXE), "--path", str(showcase_dir), "--rendering-driver", "vulkan", "--position", "-2000,-2000", "--", "--verify-shots"],
        capture_output=True,
        text=True,
        timeout=180.0,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    print("Godot verify shots rc:", ren.returncode)
    if ren.returncode != 0:
        print(ren.stderr[-800:])

    # Test actual user-facing launchers via BOTH PowerShell 5.1 and cmd.exe!
    ps_check = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(showcase_dir / "Launch_R3E_Showcase.ps1"), "--headless", "--quit"],
        capture_output=True,
        text=True,
        timeout=60.0,
    )
    cmd_check = subprocess.run(
        ["cmd.exe", "/c", str(showcase_dir / "Launch_R3E_Showcase.bat"), "--headless", "--quit"],
        capture_output=True,
        text=True,
        timeout=60.0,
    )
    launcher_summary = {
        "ps1_rc": ps_check.returncode,
        "cmd_bat_rc": cmd_check.returncode,
        "ps1_ok": ps_check.returncode == 0,
        "cmd_bat_ok": cmd_check.returncode == 0,
    }
    print("Dual-shell launcher check:", json.dumps(launcher_summary, indent=2))
    (hero_dir / "r3e_launcher_and_godot_verify.json").write_text(
        json.dumps({"godot_import": imp, "launchers": launcher_summary, "total_elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
