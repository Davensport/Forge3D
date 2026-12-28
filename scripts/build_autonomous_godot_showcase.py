"""Build interactive Godot 4.7.2 showcase H:\\Forge3D\\GodotShowcase_Autonomous\\.

Includes all 10 real exported assets/variants with consistent AgX Sky-IBL lighting,
visible HUD control legend, orbit/zoom/reset, asset/variant switch, component select/isolate,
explode, wheel rotation, detach/reattach, physics drop, drawer slide, hide props,
wireframe & lighting toggles, and verified Windows .bat/.ps1 double-click launchers.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from forge3d.evaluation.godot_showcase import (
    GODOT_DEFAULT_EXE,
    import_and_verify_godot_project,
    write_windows_showcase_launcher,
)

SHOWCASE_DIR = Path(r"H:\Forge3D\GodotShowcase_Autonomous")
EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\component_first_v01")
PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")


def _first_existing(candidates: list[Path]) -> Path | None:
    for c in candidates:
        if c and c.exists():
            return c
    return None


def build_showcase() -> dict[str, Any]:
    assets_dir = SHOWCASE_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    desk_rep = {}
    drp = EVAL_ROOT / "test_a_desktop_report.json"
    if drp.exists():
        desk_rep = json.loads(drp.read_text(encoding="utf-8"))

    acc_rep = {}
    arp = EVAL_ROOT / "acceptance_tests_summary.json"
    if arp.exists():
        acc_rep = json.loads(arp.read_text(encoding="utf-8"))

    tests = acc_rep.get("tests") or {}

    asset_specs: list[tuple[str, str, Path | None]] = [
        ("01_cart_orig", "Original Cart V3 (Standard)", PROJECTS_ROOT / "Medieval Cart V3" / "exports" / "Medieval_Cart_V3_wf_20261227_163716.glb"),
        ("02_cart_draft", "Draft Modular Cart (7f01b47)", _first_existing(list(Path(r"H:\Forge3D\Evaluation\modular_v01").rglob("*Cart*modular*.glb")))),
        ("03_cart_hybrid", "Fidelity Hybrid Cart (modular_v02)", _first_existing([Path(r"H:\Forge3D\Evaluation\modular_v02\derived_outputs\medieval_cart_v3\MedievalCart_modular.glb")])),
        ("04_cart_auto", "NEW Autonomous Component-First Cart", Path(desk_rep["final_exported_glb"]) if desk_rep.get("final_exported_glb") else None),
        ("05_cart_wheel_v1", "Autonomous Cart + Wheel V1 Override", EVAL_ROOT / "test_b_wheel_override" / "Cart_With_WheelV1_Override.glb"),
        ("06_workbench_orig", "Original Alchemy Workbench V1", _first_existing(list((PROJECTS_ROOT / "Alchemy Workbench V1" / "exports").glob("*.glb")))),
        ("07_workbench_auto", "NEW Autonomous Workbench", Path((tests.get("test_d_workbench_autonomous") or {}).get("modular_glb_path", "")) if (tests.get("test_d_workbench_autonomous") or {}).get("modular_glb_path") else None),
        ("08_sword_auto", "Fantasy Sword (Component-First)", Path((tests.get("test_e_sword") or {}).get("modular_glb_path", "")) if (tests.get("test_e_sword") or {}).get("modular_glb_path") else None),
        ("09_anvil_v2", "Anvil V2 (Standard Regression)", _first_existing(list((PROJECTS_ROOT / "Anvil Test V2" / "exports").glob("*.glb")))),
        ("10_unfamiliar_u01", "Unfamiliar Asset U01 (Neutral Refs)", Path((tests.get("test_e_unfamiliar_u01") or {}).get("modular_glb_path", "")) if (tests.get("test_e_unfamiliar_u01") or {}).get("modular_glb_path") else None),
    ]

    copied: list[dict[str, str]] = []
    expected_rels: list[str] = []
    for key, label, src in asset_specs:
        if src is None or not src.exists():
            print(f"[SKIP] Missing asset {key}: {src}")
            continue
        dst = assets_dir / f"{key}.glb"
        shutil.copy2(src, dst)
        copied.append({"key": key, "label": label, "file": f"res://assets/{key}.glb"})
        expected_rels.append(f"assets/{key}.glb")

    manifest_json = json.dumps(copied, indent=2)
    (SHOWCASE_DIR / "assets_manifest.json").write_text(manifest_json, encoding="utf-8")

    (SHOWCASE_DIR / "project.godot").write_text(
        'config_version=5\n\n[application]\n'
        'config/name="Forge3D Autonomous Component-First Showcase"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7")\n\n'
        '[display]\nwindow/size/viewport_width=1440\nwindow/size/viewport_height=900\n',
        encoding="utf-8",
    )
    (SHOWCASE_DIR / "showcase.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n'
        '[ext_resource type="Script" path="res://autonomous_showcase.gd" id="1"]\n'
        '[node name="Showcase" type="Node3D"]\n'
        'script = ExtResource("1")\n',
        encoding="utf-8",
    )

    gd_code = r'''extends Node3D

var items := []
var cur_idx := 0
var active_root: Node3D = null
var meshes := []
var base_pos := {}
var selected_mesh_idx := -1

var cam: Camera3D
var target := Vector3.ZERO
var dist := 2.8
var yaw := 0.55
var pitch := -0.22
var dragging := false
var spinning := false
var exploded := false
var drawers_open := false
var props_hidden := false
var wheel_detached := false
var wireframe := false
var alt_light := false
var isolate_mode := false

var key_light: DirectionalLight3D
var hud: Label
var phys_wheel: RigidBody3D = null

func _ready():
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.24, 0.27, 0.33)
	sky_mat.sky_horizon_color = Color(0.45, 0.48, 0.53)
	sky_mat.ground_bottom_color = Color(0.14, 0.16, 0.20)
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.12, 0.14, 0.17)
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.55
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	key_light = DirectionalLight3D.new()
	key_light.light_energy = 1.65
	key_light.rotation_degrees = Vector3(-38, 34, 0)
	key_light.shadow_enabled = true
	add_child(key_light)
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.65
	fill.rotation_degrees = Vector3(-24, -46, 0)
	add_child(fill)
	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.85
	rim.rotation_degrees = Vector3(-28, 154, 0)
	add_child(rim)

	# Ground plane for physics wheel drop
	var gbody := StaticBody3D.new()
	var gcol := CollisionShape3D.new()
	var gsh := BoxShape3D.new()
	gsh.size = Vector3(12, 0.2, 12)
	gcol.shape = gsh
	gcol.position = Vector3(0, -0.1, 0)
	gbody.add_child(gcol)
	add_child(gbody)

	cam = Camera3D.new()
	cam.fov = 36.0
	add_child(cam)
	cam.make_current()

	var canvas := CanvasLayer.new()
	add_child(canvas)
	hud = Label.new()
	hud.position = Vector2(16, 14)
	canvas.add_child(hud)

	var mf = FileAccess.open("res://assets_manifest.json", FileAccess.READ)
	if mf != null:
		var parsed = JSON.parse_string(mf.get_as_text())
		if typeof(parsed) == TYPE_ARRAY:
			items = parsed
	if items.size() > 0:
		load_asset(0)

func load_asset(idx: int):
	if idx < 0 or idx >= items.size():
		return
	cur_idx = idx
	if active_root != null:
		active_root.queue_free()
		active_root = null
	if phys_wheel != null:
		phys_wheel.queue_free()
		phys_wheel = null
	meshes.clear()
	base_pos.clear()
	exploded = false; drawers_open = false; props_hidden = false; wheel_detached = false; isolate_mode = false; selected_mesh_idx = -1

	var packed = ResourceLoader.load(items[idx]["file"])
	if packed == null:
		return
	active_root = packed.instantiate()
	add_child(active_root)

	var first := true
	var aabb := AABB()
	var stk = [active_root]
	while stk.size() > 0:
		var n = stk.pop_back()
		if n is Node3D:
			base_pos[n] = n.position
		if n is MeshInstance3D and n.mesh != null:
			meshes.append(n)
			var ba = n.global_transform * n.mesh.get_aabb()
			aabb = ba if first else aabb.merge(ba)
			first = false
		for c in n.get_children():
			stk.append(c)
	if not first:
		target = aabb.position + aabb.size * 0.5
		dist = max(aabb.size.x, max(aabb.size.y, aabb.size.z)) * 1.95
	_update_cam()
	_update_hud()

func _update_cam():
	var pos := target + Vector3(sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)) * dist
	cam.look_at_from_position(pos, target, Vector3.UP)

func _update_hud():
	var lbl = items[cur_idx]["label"] if cur_idx < items.size() else "None"
	var sel = meshes[selected_mesh_idx].name if (selected_mesh_idx >= 0 and selected_mesh_idx < meshes.size()) else "All"
	hud.text = "Forge3D Autonomous Showcase | [" + str(cur_idx + 1) + "/" + str(items.size()) + "] " + str(lbl) + "\nSelected Part: " + str(sel) + " | Drag: Orbit | Scroll: Zoom | [R] Reset | [Left/Right] Asset\n[Space] Spin Wheels | [D] Detach Wheel | [P] Physics Drop | [O] Open Drawers | [H] Hide Props\n[E] Explode | [Tab] Next Part | [I] Isolate Part | [W] Wireframe | [M] Lighting"

func _process(dt):
	if spinning and active_root != null:
		for n in base_pos.keys():
			if n is Node3D and str(n.name).to_lower().contains("wheel_") and (n.get_parent() == active_root or str(n.get_parent().name).to_lower().contains("cargobody")):
				n.rotate_object_local(Vector3.RIGHT, dt * 1.6)

func _toggle_explode():
	exploded = not exploded
	for n in base_pos.keys():
		if n is Node3D and n != active_root:
			var bp: Vector3 = base_pos[n]
			if exploded:
				var nl = str(n.name).to_lower()
				if nl.contains("wheel_left"): n.position = bp + Vector3(0.4, 0, 0)
				elif nl.contains("wheel_right"): n.position = bp + Vector3(-0.4, 0, 0)
				elif nl.contains("drawer"): n.position = bp + Vector3(0, 0, 0.35)
				elif nl.contains("potion") or nl.contains("mortar") or nl.contains("book") or nl.contains("candle") or nl.contains("scroll"): n.position = bp + Vector3(0, 0.25, 0)
			else:
				n.position = bp

func _toggle_drawers():
	drawers_open = not drawers_open
	for n in base_pos.keys():
		var nl = str(n.name).to_lower()
		if nl.contains("drawer_left") or nl.contains("drawer_right"):
			if not nl.contains("_box") and not nl.contains("_front") and not nl.contains("_handle"):
				n.position = base_pos[n] + (Vector3(0, 0, 0.42) if drawers_open else Vector3.ZERO)

func _toggle_props():
	props_hidden = not props_hidden
	for n in base_pos.keys():
		var nl = str(n.name).to_lower()
		if nl.contains("potion") or nl.contains("mortar") or nl.contains("spellbook") or nl.contains("candle") or nl.contains("scroll") or nl.contains("lower_"):
			n.visible = not props_hidden

func _toggle_detach():
	wheel_detached = not wheel_detached
	for n in base_pos.keys():
		if str(n.name).to_lower().ends_with("wheel_left"):
			n.position = base_pos[n] + (Vector3(0.55, 0, 0) if wheel_detached else Vector3.ZERO)

func _drop_wheel_physics():
	if phys_wheel != null:
		phys_wheel.queue_free(); phys_wheel = null; return
	for n in base_pos.keys():
		if str(n.name).to_lower().ends_with("wheel_left") and n is Node3D:
			var dup = n.duplicate()
			phys_wheel = RigidBody3D.new()
			phys_wheel.global_transform = n.global_transform
			phys_wheel.position += Vector3(0.45, 0.6, 0)
			var col := CollisionShape3D.new()
			var sh := CylinderShape3D.new()
			sh.radius = 0.36; sh.height = 0.14
			col.shape = sh; col.rotation_degrees = Vector3(0, 0, 90)
			phys_wheel.add_child(col)
			dup.position = Vector3.ZERO
			phys_wheel.add_child(dup)
			add_child(phys_wheel)
			phys_wheel.apply_impulse(Vector3(0.6, 0.8, 0.2))
			break

func _unhandled_input(ev):
	if ev is InputEventMouseButton:
		if ev.button_index == MOUSE_BUTTON_LEFT: dragging = ev.pressed
		elif ev.button_index == MOUSE_BUTTON_WHEEL_UP: dist = max(0.35, dist * 0.88); _update_cam()
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN: dist = min(22.0, dist * 1.14); _update_cam()
	elif ev is InputEventMouseMotion and dragging:
		yaw -= ev.relative.x * 0.008; pitch = clamp(pitch - ev.relative.y * 0.008, -1.25, 1.25); _update_cam()
	elif ev is InputEventKey and ev.pressed:
		match ev.keycode:
			KEY_R: yaw = 0.55; pitch = -0.22; _update_cam()
			KEY_RIGHT: load_asset((cur_idx + 1) % max(1, items.size()))
			KEY_LEFT: load_asset((cur_idx - 1 + items.size()) % max(1, items.size()))
			KEY_SPACE: spinning = not spinning
			KEY_E: _toggle_explode()
			KEY_O: _toggle_drawers()
			KEY_H: _toggle_props()
			KEY_D: _toggle_detach()
			KEY_P: _drop_wheel_physics()
			KEY_W:
				wireframe = not wireframe
				get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if wireframe else Viewport.DEBUG_DRAW_DISABLED
			KEY_M:
				alt_light = not alt_light
				key_light.rotation_degrees = Vector3(-52, -38, 0) if alt_light else Vector3(-38, 34, 0)
			KEY_TAB:
				if meshes.size() > 0:
					selected_mesh_idx = (selected_mesh_idx + 1) % meshes.size()
					_update_hud()
			KEY_I:
				isolate_mode = not isolate_mode
				for i in range(meshes.size()):
					meshes[i].visible = (not isolate_mode) or (i == selected_mesh_idx)
'''
    (SHOWCASE_DIR / "autonomous_showcase.gd").write_text(gd_code, encoding="utf-8")
    write_windows_showcase_launcher(
        SHOWCASE_DIR, GODOT_DEFAULT_EXE,
        base_name="Launch_Autonomous_Showcase",
        title="Forge3D Autonomous Component-First Showcase",
    )
    imp = import_and_verify_godot_project(SHOWCASE_DIR, GODOT_DEFAULT_EXE, expected_rels)
    res = {"showcase_dir": str(SHOWCASE_DIR), "asset_count": len(copied), "import_verify": imp}
    (EVAL_ROOT / "godot_showcase_verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Showcase built: {len(copied)} assets, ok={imp.get('ok')}, errors={imp.get('errors')}")
    return res


if __name__ == "__main__":
    build_showcase()
