"""Interactive Godot 4.7.2 Modular Showcase builder & strict-ASCII Windows launcher.

Builds H:\\Forge3D\\GodotShowcase_Modular with 5 real GLB scenes:
  [1] Medieval Cart (Original vs Modular, Wheel Spin, Rolling Travel, L/R Detach, RigidBody3D Physics Drop, Exploded, Wireframe)
  [2] Alchemy Workbench (Original vs Modular, L/R Sliding Drawers, Lift Potion Bottle, Move Mortar, Exploded)
  [3] Fantasy Sword (Original vs Modular, Exploded, Emerald/Ruby/Sapphire Gem Swap, Grip Socket Gizmo)
  [4] Anvil V2 Regression (Original V2 vs Optional 2-Part Modular)
  [5] Component Library Reuse (Secondary 2-wheel hand-truck reusing saved Cart Wheel)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from forge3d.evaluation.godot_showcase import (
    GODOT_DEFAULT_EXE,
    import_and_verify_godot_project,
    write_windows_showcase_launcher,
)

_SHOWCASE_GD = r'''extends Node3D

var cam: Camera3D
var target := Vector3(0.0, 0.0, 0.0)
var dist := 3.6
var yaw := 0.58
var pitch := 0.24
var dragging := false
var hud: Label

var active_scene := 1
var compare_mode := 3   # Scene 1: 0=Original, 1=Draft Modular, 2=Fidelity Hybrid, 3=3-Way Lineup; Others: 0=Orig, 1=Mod, 2=Side-by-Side
var exploded := false
var wireframe := false

# Cart state
var cart_orig: Node3D
var cart_draft: Node3D
var cart_mod: Node3D
var cart_wheel_l: Node3D
var cart_wheel_r: Node3D
var cart_wl_rest := Transform3D()
var cart_wr_rest := Transform3D()
var cart_mod_rest := Transform3D()
var cart_spin := false
var cart_roll := false
var cart_roll_phase := 0.0
var wheel_radius := 0.41
var wl_detached := false
var wr_detached := false
var phys_wheel_body: RigidBody3D = null
var phys_active := false

# Workbench state
var wb_orig: Node3D
var wb_mod: Node3D
var wb_drw_l: Node3D
var wb_drw_r: Node3D
var wb_bottle_g: Node3D
var wb_mortar: Node3D
var wb_dl_rest := Vector3.ZERO
var wb_dr_rest := Vector3.ZERO
var wb_bg_rest := Vector3.ZERO
var wb_mr_rest := Vector3.ZERO
var drw_l_open := false
var drw_r_open := false
var bottle_lifted := false
var mortar_moved := false

# Sword state
var sw_orig: Node3D
var sw_mod: Node3D
var sw_gem_nodes: Array = []
var sw_gem_idx := 0
var sw_grip_gizmo: Node3D
var sw_rest_pos: Dictionary = {}

# Anvil state
var av_orig: Node3D
var av_mod: Node3D
var av_upper: Node3D
var av_upper_rest := Vector3.ZERO

# Library Reuse state
var sec_mod: Node3D
var sec_wl: Node3D
var sec_wr: Node3D
var sec_wl_rest := Vector3.ZERO
var sec_wr_rest := Vector3.ZERO
var sec_spin := false

var scene_roots: Dictionary = {}
var exp_rest: Dictionary = {}

func _ready():
	_setup_env()
	_load_assets()
	cam = Camera3D.new()
	cam.fov = 36.0
	cam.near = 0.02
	cam.far = 200.0
	add_child(cam)
	cam.make_current()

	var canvas := CanvasLayer.new()
	add_child(canvas)
	var bg := ColorRect.new()
	bg.color = Color(0.06, 0.07, 0.10, 0.80)
	bg.position = Vector2(10, 10)
	bg.size = Vector2(1180, 62)
	canvas.add_child(bg)
	hud = Label.new()
	hud.position = Vector2(18, 16)
	hud.add_theme_font_size_override("font_size", 14)
	canvas.add_child(hud)

	_switch_scene(1)

func _setup_env():
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.28, 0.31, 0.37)
	sky_mat.sky_horizon_color = Color(0.46, 0.49, 0.54)
	sky_mat.ground_bottom_color = Color(0.24, 0.26, 0.30)
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.145, 0.16, 0.19)
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.58
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var key := DirectionalLight3D.new()
	key.light_energy = 1.65
	key.rotation_degrees = Vector3(-36, 36, 0)
	key.shadow_enabled = true
	add_child(key)
	var fill := DirectionalLight3D.new()
	fill.light_energy = 0.70
	fill.rotation_degrees = Vector3(-22, -48, 0)
	add_child(fill)
	var rim := DirectionalLight3D.new()
	rim.light_energy = 0.82
	rim.rotation_degrees = Vector3(-26, 152, 0)
	add_child(rim)

	# Subtle ground plane & static physics collider for Real Physics wheel drop demo
	var floor_body := StaticBody3D.new()
	var floor_mesh := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(28, 28)
	floor_mesh.mesh = pm
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(0.21, 0.23, 0.27)
	fmat.roughness = 0.88
	floor_mesh.material_override = fmat
	floor_body.add_child(floor_mesh)
	var col := CollisionShape3D.new()
	var bs := BoxShape3D.new()
	bs.size = Vector3(28, 0.2, 28)
	col.shape = bs
	col.position = Vector3(0, -0.1, 0)
	floor_body.add_child(col)
	floor_body.position = Vector3(0, -0.56, 0)
	add_child(floor_body)

func _spawn(res_path: String, parent: Node3D) -> Node3D:
	if not ResourceLoader.exists(res_path):
		return Node3D.new()
	var pk = ResourceLoader.load(res_path)
	if pk == null:
		return Node3D.new()
	var inst = pk.instantiate()
	parent.add_child(inst)
	return inst

func _find_part(root: Node, needle: String) -> Node3D:
	var stk: Array = [root]
	var nl := needle.to_lower()
	while stk.size() > 0:
		var n: Node = stk.pop_back()
		if n is Node3D and str(n.name).to_lower().find(nl) >= 0:
			return n as Node3D
		for c in n.get_children():
			stk.append(c)
	return null

func _find_all_meshes(root: Node) -> Array:
	var out: Array = []
	var stk: Array = [root]
	while stk.size() > 0:
		var n: Node = stk.pop_back()
		if n is MeshInstance3D:
			out.append(n)
		for c in n.get_children():
			stk.append(c)
	return out

func _ground_to_y(node: Node3D, target_min_y: float):
	var ms := _find_all_meshes(node)
	if ms.size() == 0:
		return
	var first := true
	var mn_y := 0.0
	for m in ms:
		var mi: MeshInstance3D = m as MeshInstance3D
		if mi.mesh != null:
			var a := mi.global_transform * mi.mesh.get_aabb()
			mn_y = a.position.y if first else minf(mn_y, a.position.y)
			first = false
	if not first:
		node.position.y += (target_min_y - mn_y)

func _load_assets():
	for i in range(1, 6):
		var r := Node3D.new()
		r.visible = false
		add_child(r)
		scene_roots[i] = r

	# [1] Medieval Cart (3-Way: Original V3 vs Draft Modular 7f01b47 vs Fidelity Hybrid NEW)
	var r1: Node3D = scene_roots[1]
	cart_orig = _spawn("res://assets/cart_orig.glb", r1)
	cart_draft = _spawn("res://assets/cart_draft.glb", r1)
	cart_mod = _spawn("res://assets/cart_mod.glb", r1)
	cart_orig.position = Vector3(-2.35, 0.0, 0.0)
	cart_draft.position = Vector3(0.0, 0.0, 0.0)
	cart_mod.position = Vector3(2.35, 0.0, 0.0)
	cart_mod_rest = cart_mod.transform
	cart_wheel_l = _find_part(cart_mod, "wheel_left")
	cart_wheel_r = _find_part(cart_mod, "wheel_right")
	if cart_wheel_l != null:
		cart_wl_rest = cart_wheel_l.transform
	if cart_wheel_r != null:
		cart_wr_rest = cart_wheel_r.transform
	_record_rest_positions(cart_mod, "c_")

	# [2] Alchemy Workbench
	var r2: Node3D = scene_roots[2]
	wb_orig = _spawn("res://assets/workbench_orig.glb", r2)
	wb_mod = _spawn("res://assets/workbench_mod.glb", r2)
	wb_orig.position = Vector3(-1.45, 0.44, 0.0)
	wb_mod.position = Vector3(1.45, 0.44, 0.0)
	wb_drw_l = _find_part(wb_mod, "drawer_left")
	wb_drw_r = _find_part(wb_mod, "drawer_right")
	wb_bottle_g = _find_part(wb_mod, "potion_green")
	wb_mortar = _find_part(wb_mod, "mortar")
	if wb_drw_l != null: wb_dl_rest = wb_drw_l.position
	if wb_drw_r != null: wb_dr_rest = wb_drw_r.position
	if wb_bottle_g != null: wb_bg_rest = wb_bottle_g.position
	if wb_mortar != null: wb_mr_rest = wb_mortar.position
	_record_rest_positions(wb_mod, "w_")

	# [3] Fantasy Sword
	var r3: Node3D = scene_roots[3]
	sw_orig = _spawn("res://assets/sword_orig.glb", r3)
	sw_mod = _spawn("res://assets/sword_mod.glb", r3)
	sw_orig.position = Vector3(-0.75, 0.48, 0.0)
	sw_mod.position = Vector3(0.75, 0.25, 0.0)
	var gn := _find_part(sw_mod, "gemstone")
	if gn != null:
		sw_gem_nodes = _find_all_meshes(gn)
	sw_grip_gizmo = MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = 0.055; sm.height = 0.11
	sw_grip_gizmo.mesh = sm
	var gmat := StandardMaterial3D.new()
	gmat.albedo_color = Color(1.0, 0.25, 0.18, 0.85)
	gmat.emission_enabled = true; gmat.emission = Color(1.0, 0.35, 0.15)
	sw_grip_gizmo.material_override = gmat
	sw_grip_gizmo.visible = false
	sw_mod.add_child(sw_grip_gizmo)
	_record_rest_positions(sw_mod, "s_")

	# [4] Anvil V2
	var r4: Node3D = scene_roots[4]
	av_orig = _spawn("res://assets/anvil_orig.glb", r4)
	av_mod = _spawn("res://assets/anvil_mod.glb", r4)
	av_orig.position = Vector3(-1.35, 0.44, 0.0)
	av_mod.position = Vector3(1.35, 0.44, 0.0)
	av_upper = _find_part(av_mod, "upper")
	if av_upper != null: av_upper_rest = av_upper.position

	# [5] Reusable Wheel Library Secondary Assembly
	var r5: Node3D = scene_roots[5]
	sec_mod = _spawn("res://assets/secondary_truck.glb", r5)
	sec_mod.position = Vector3(0.0, -0.56, 0.0)
	sec_wl = _find_part(sec_mod, "wheel_left")
	sec_wr = _find_part(sec_mod, "wheel_right")
	if sec_wl != null: sec_wl_rest = sec_wl.position
	if sec_wr != null: sec_wr_rest = sec_wr.position
	_record_rest_positions(sec_mod, "l_")

func _record_rest_positions(root: Node, prefix: String):
	for m in _find_all_meshes(root):
		var n: Node3D = m as Node3D
		exp_rest[prefix + str(n.get_path())] = n.position

func _apply_compare_visibility():
	if active_scene == 1:
		var m := compare_mode % 4
		cart_orig.visible = (m == 0 or m == 3)
		cart_draft.visible = (m == 1 or m == 3)
		cart_mod.visible = (m == 2 or m == 3)
		if m == 0:
			cart_orig.position.x = 0.0
		elif m == 1:
			cart_draft.position.x = 0.0
		elif m == 2:
			cart_mod.position.x = 0.0
		else:
			cart_orig.position.x = -2.35
			cart_draft.position.x = 0.0
			cart_mod.position.x = 2.35
		return
	var mm := compare_mode % 3
	var show_o := (mm == 0 or mm == 2)
	var show_m := (mm == 1 or mm == 2)
	if active_scene == 2:
		wb_orig.visible = show_o; wb_mod.visible = show_m
		wb_orig.position.x = 0.0 if mm == 0 else -1.45
		wb_mod.position.x = 0.0 if mm == 1 else 1.45
	elif active_scene == 3:
		sw_orig.visible = show_o; sw_mod.visible = show_m
		sw_orig.position.x = 0.0 if mm == 0 else -0.75
		sw_mod.position.x = 0.0 if mm == 1 else 0.75
	elif active_scene == 4:
		av_orig.visible = show_o; av_mod.visible = show_m
		av_orig.position.x = 0.0 if mm == 0 else -1.35
		av_mod.position.x = 0.0 if mm == 1 else 1.35

func _switch_scene(idx: int):
	active_scene = idx
	_clear_physics_wheel()
	for k in scene_roots.keys():
		scene_roots[k].visible = (k == idx)
	exploded = false
	_apply_compare_visibility()
	if idx == 1: target = Vector3(0.0, 0.0, 0.0); dist = 6.2; yaw = 0.44; pitch = 0.22
	elif idx == 2: target = Vector3(0.0, 0.44, 0.0); dist = 4.9; yaw = 0.35; pitch = 0.22
	elif idx == 3: target = Vector3(0.0, 0.45, 0.0); dist = 2.9; yaw = 0.22; pitch = 0.12
	elif idx == 4: target = Vector3(0.0, 0.38, 0.0); dist = 4.2; yaw = 0.48; pitch = 0.24
	elif idx == 5: target = Vector3(0.0, 0.25, 0.0); dist = 2.9; yaw = 0.55; pitch = 0.22
	_update_cam()
	_update_hud()

func _clear_physics_wheel():
	if phys_wheel_body != null and is_instance_valid(phys_wheel_body):
		phys_wheel_body.queue_free()
	phys_wheel_body = null
	phys_active = false

func _spawn_physics_wheel_drop():
	_clear_physics_wheel()
	if cart_wheel_l == null:
		return
	phys_wheel_body = RigidBody3D.new()
	phys_wheel_body.mass = 8.0
	phys_wheel_body.position = Vector3(cart_mod.position.x + 1.1, 1.35, 0.0)
	phys_wheel_body.linear_velocity = Vector3(0.0, 0.0, 0.9)
	var dup_w: Node3D = cart_wheel_l.duplicate() as Node3D
	dup_w.position = Vector3.ZERO
	dup_w.rotation = Vector3.ZERO
	phys_wheel_body.add_child(dup_w)
	var col := CollisionShape3D.new()
	var cs := CylinderShape3D.new()
	cs.radius = wheel_radius
	cs.height = 0.095
	col.shape = cs
	col.rotation_degrees = Vector3(0.0, 0.0, 90.0)
	phys_wheel_body.add_child(col)
	add_child(phys_wheel_body)
	phys_active = true
	_update_hud()

func _process(delta: float):
	if active_scene == 1:
		if cart_spin and cart_wheel_l != null and not wl_detached:
			cart_wheel_l.rotate_x(delta * 2.2)
		if cart_spin and cart_wheel_r != null and not wr_detached:
			cart_wheel_r.rotate_x(delta * 2.2)
		if cart_roll:
			var prev_z := cart_roll_phase
			cart_roll_phase = sin(Time.get_ticks_msec() * 0.0012) * 1.15
			var dz := cart_roll_phase - prev_z
			cart_mod.position.z = cart_roll_phase
			# Exact synchronized rolling equation: d_theta = dz / wheel_radius
			var d_theta := dz / maxf(wheel_radius, 0.05)
			if cart_wheel_l != null and not wl_detached: cart_wheel_l.rotate_x(d_theta)
			if cart_wheel_r != null and not wr_detached: cart_wheel_r.rotate_x(d_theta)
	elif active_scene == 5 and sec_spin:
		if sec_wl != null: sec_wl.rotate_x(delta * 2.0)
		if sec_wr != null: sec_wr.rotate_x(delta * 2.0)

func _toggle_explode():
	exploded = not exploded
	if active_scene == 1:
		if cart_wheel_l != null: cart_wheel_l.position.x = cart_wl_rest.origin.x + (0.65 if exploded else 0.0)
		if cart_wheel_r != null: cart_wheel_r.position.x = cart_wr_rest.origin.x - (0.65 if exploded else 0.0)
	elif active_scene == 2:
		if wb_drw_l != null: wb_drw_l.position.z = wb_dl_rest.z + (0.48 if exploded else 0.0)
		if wb_drw_r != null: wb_drw_r.position.z = wb_dr_rest.z + (0.48 if exploded else 0.0)
		if wb_bottle_g != null: wb_bottle_g.position.y = wb_bg_rest.y + (0.35 if exploded else 0.0)
		if wb_mortar != null: wb_mortar.position.y = wb_mr_rest.y + (0.28 if exploded else 0.0)
	elif active_scene == 3:
		var bl := _find_part(sw_mod, "blade")
		var pm := _find_part(sw_mod, "pommel")
		var cg := _find_part(sw_mod, "crossguard")
		if bl != null: bl.position.y += (0.42 if exploded else -0.42)
		if cg != null: cg.position.y += (0.14 if exploded else -0.14)
		if pm != null: pm.position.y += (-0.28 if exploded else 0.28)
	elif active_scene == 4 and av_upper != null:
		av_upper.position.y = av_upper_rest.y + (0.52 if exploded else 0.0)
	elif active_scene == 5:
		if sec_wl != null: sec_wl.position.x = sec_wl_rest.x + (0.48 if exploded else 0.0)
		if sec_wr != null: sec_wr.position.x = sec_wr_rest.x - (0.48 if exploded else 0.0)
	_update_hud()

func _toggle_wireframe():
	wireframe = not wireframe
	get_viewport().debug_draw = Viewport.DEBUG_DRAW_WIREFRAME if wireframe else Viewport.DEBUG_DRAW_DISABLED
	_update_hud()

func _cycle_gem():
	sw_gem_idx = (sw_gem_idx + 1) % 3
	var cols := [Color(0.08, 0.72, 0.34), Color(0.90, 0.12, 0.18), Color(0.14, 0.38, 0.94)]
	for mi in sw_gem_nodes:
		var m := StandardMaterial3D.new()
		m.albedo_color = cols[sw_gem_idx]
		m.roughness = 0.06
		m.emission_enabled = true; m.emission = cols[sw_gem_idx]; m.emission_energy_multiplier = 0.28
		(mi as MeshInstance3D).material_override = m
	_update_hud()

func _update_cam():
	var pos := target + Vector3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)) * dist
	cam.look_at_from_position(pos, target, Vector3.UP)

func _update_hud():
	var names: Array = ["", "1: Medieval Cart", "2: Alchemy Workbench", "3: Fantasy Sword", "4: Anvil V2", "5: Library Wheel Reuse"]
	var sname: String = str(names[active_scene])
	var mode_tag: String = "MODE: GODOT PHYSICS" if phys_active else "MODE: AUTHORED ARTICULATION"
	var l1: String = "Forge3D Modular Showcase (Fidelity v2) | " + sname + " | " + mode_tag + " | Keys [1-5] Scene | [M] Compare/Lineup | [E] Explode | [F] Wire"
	var l2: String = ""
	if active_scene == 1:
		var cm_labels: Array = ["Original V3", "Draft Modular (7f01b47)", "Fidelity Hybrid (NEW)", "3-Way Lineup (Orig | Draft | Fidelity)"]
		l2 = "[M] View: " + str(cm_labels[compare_mode % 4]) + " | [W] Spin | [T] Roll | [L/R] Detach Wheels | [P] Physics Drop"
	elif active_scene == 2:
		l2 = "[D] Left Drawer | [G] Right Drawer | [B] Lift Green Bottle | [K] Move Mortar"
	elif active_scene == 3:
		l2 = "[G] Swap Gemstone (Emerald/Ruby/Sapphire) | [S] Toggle Equipment Grip Socket"
	elif active_scene == 5:
		l2 = "[W] Spin Reused Library Wheels (Zero AI pass!)"
	hud.text = l1 + "\n" + l2

func _unhandled_input(ev):
	if ev is InputEventMouseButton:
		if ev.button_index == MOUSE_BUTTON_LEFT: dragging = ev.pressed
		elif ev.button_index == MOUSE_BUTTON_WHEEL_UP: dist = maxf(0.5, dist * 0.88); _update_cam()
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN: dist = minf(16.0, dist * 1.14); _update_cam()
	elif ev is InputEventMouseMotion and dragging:
		yaw -= ev.relative.x * 0.008; pitch = clampf(pitch + ev.relative.y * 0.008, -0.9, 1.35); _update_cam()
	elif ev is InputEventKey and ev.pressed:
		match ev.keycode:
			KEY_1: _switch_scene(1)
			KEY_2: _switch_scene(2)
			KEY_3: _switch_scene(3)
			KEY_4: _switch_scene(4)
			KEY_5: _switch_scene(5)
			KEY_M:
				if active_scene == 1: compare_mode = (compare_mode + 1) % 4
				else: compare_mode = (compare_mode + 1) % 3
				_apply_compare_visibility(); _update_hud()
			KEY_E: _toggle_explode()
			KEY_F: _toggle_wireframe()
			KEY_W:
				if active_scene == 1: cart_spin = not cart_spin
				elif active_scene == 5: sec_spin = not sec_spin
				_update_hud()
			KEY_T:
				if active_scene == 1: cart_roll = not cart_roll; _update_hud()
			KEY_L:
				if active_scene == 1 and cart_wheel_l != null:
					wl_detached = not wl_detached
					cart_wheel_l.position.x = cart_wl_rest.origin.x + (1.05 if wl_detached else 0.0)
					_update_hud()
			KEY_R:
				if active_scene == 1 and cart_wheel_r != null:
					wr_detached = not wr_detached
					cart_wheel_r.position.x = cart_wr_rest.origin.x - (1.05 if wr_detached else 0.0)
					_update_hud()
			KEY_P:
				if active_scene == 1: _spawn_physics_wheel_drop()
			KEY_D:
				if active_scene == 2 and wb_drw_l != null:
					drw_l_open = not drw_l_open
					wb_drw_l.position.z = wb_dl_rest.z + (0.42 if drw_l_open else 0.0)
			KEY_G:
				if active_scene == 2 and wb_drw_r != null:
					drw_r_open = not drw_r_open
					wb_drw_r.position.z = wb_dr_rest.z + (0.42 if drw_r_open else 0.0)
				elif active_scene == 3:
					_cycle_gem()
			KEY_B:
				if active_scene == 2 and wb_bottle_g != null:
					bottle_lifted = not bottle_lifted
					wb_bottle_g.position.y = wb_bg_rest.y + (0.36 if bottle_lifted else 0.0)
			KEY_K:
				if active_scene == 2 and wb_mortar != null:
					mortar_moved = not mortar_moved
					wb_mortar.position.z = wb_mr_rest.z + (0.28 if mortar_moved else 0.0)
			KEY_S:
				if active_scene == 3 and sw_grip_gizmo != null:
					sw_grip_gizmo.visible = not sw_grip_gizmo.visible
'''


def build_modular_showcase(
    showcase_dir: str | Path,
    asset_paths: dict[str, str | Path],
    godot_exe: str | Path = GODOT_DEFAULT_EXE,
) -> dict[str, Any]:
    """Assemble & verify the interactive Godot 4.7.2 Modular Showcase."""
    sdir = Path(showcase_dir).resolve()
    assets_dir = sdir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    copied_rel: list[str] = []
    for key, src_p in asset_paths.items():
        sp = Path(src_p).resolve()
        if sp.exists():
            dst = assets_dir / f"{key}.glb"
            shutil.copy2(sp, dst)
            copied_rel.append(f"assets/{key}.glb")

    (sdir / "project.godot").write_text(
        'config_version=5\n\n[application]\nconfig/name="Forge3D Modular Showcase"\n'
        'run/main_scene="res://showcase.tscn"\nconfig/features=PackedStringArray("4.7")\n\n'
        '[display]\nwindow/size/viewport_width=1440\nwindow/size/viewport_height=840\n',
        encoding="utf-8",
    )
    (sdir / "showcase.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n'
        '[ext_resource type="Script" path="res://modular_showcase.gd" id="1"]\n'
        '[node name="ModularShowcase" type="Node3D"]\n'
        'script = ExtResource("1")\n',
        encoding="utf-8",
    )
    (sdir / "modular_showcase.gd").write_text(_SHOWCASE_GD, encoding="utf-8")

    gexe = Path(godot_exe).resolve()
    launchers = write_windows_showcase_launcher(
        sdir,
        gexe,
        base_name="Launch_Modular_Showcase",
        title="Forge3D Modular Asset Showcase",
    )
    imp = import_and_verify_godot_project(sdir, gexe, copied_rel, timeout=180.0)
    return {
        "showcase_dir": str(sdir),
        "launchers": launchers,
        "copied_assets": copied_rel,
        "import_report": imp,
    }
