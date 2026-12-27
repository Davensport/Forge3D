"""Two-level glTF 2.0 structural audit & real headless Godot 4.x import smoke verification."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from forge3d.components.exporter import parse_glb_json_chunk
from forge3d.texturing.schemas import GodotImportVerification


def verify_baked_glb_structural(
    glb_path: str | Path,
    *,
    expected_sockets: list[str] | None = None,
    expected_components: list[str] | None = None,
) -> dict[str, Any]:
    """Verify structural glTF 2.0 attributes (UVs, Normals, Tangents, Materials, Sockets, Transforms)."""
    p = Path(glb_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"GLB not found: {p}")
    gltf = parse_glb_json_chunk(p)
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    node_names = [str(n.get("name") or "") for n in nodes]
    socket_nodes = [n for n in nodes if str(n.get("name") or "").startswith("Socket_")]

    has_uv = False
    has_normal = False
    has_tangent = False
    prim_count = 0
    for m in meshes:
        for prim in m.get("primitives") or []:
            prim_count += 1
            attrs = prim.get("attributes") or {}
            if "TEXCOORD_0" in attrs:
                has_uv = True
            if "NORMAL" in attrs:
                has_normal = True
            if "TANGENT" in attrs:
                has_tangent = True

    mats_with_normal = sum(1 for mat in materials if mat.get("normalTexture") is not None)
    mats_with_occlusion = sum(1 for mat in materials if mat.get("occlusionTexture") is not None)
    mats_with_albedo = sum(
        1 for mat in materials
        if (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") is not None
    )
    mats_with_mr = sum(
        1 for mat in materials
        if (mat.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture") is not None
    )
    shared_orm_mats = sum(
        1 for mat in materials
        if mat.get("occlusionTexture") is not None
        and (mat.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture") is not None
        and mat["occlusionTexture"].get("index") == mat["pbrMetallicRoughness"]["metallicRoughnessTexture"].get("index")
    )

    transforms_finite = True
    for n in nodes:
        for key in ("translation", "rotation", "scale", "matrix"):
            vals = n.get(key)
            if vals and not all(math.isfinite(float(x)) for x in vals):
                transforms_finite = False

    missing_sockets = [
        (s if s.startswith("Socket_") else f"Socket_{s}")
        for s in (expected_sockets or [])
        if (s if s.startswith("Socket_") else f"Socket_{s}") not in node_names
    ]
    missing_components = [
        c for c in (expected_components or [])
        if not any(c.lower() in nn.lower() for nn in node_names)
    ]

    ok = (
        prim_count > 0
        and has_uv
        and has_normal
        and transforms_finite
        and not missing_sockets
        and not missing_components
    )
    return {
        "path": str(p),
        "size_bytes": int(p.stat().st_size),
        "structural_glb_ok": ok,
        "node_count": len(nodes),
        "mesh_count": len(meshes),
        "primitive_count": prim_count,
        "material_count": len(materials),
        "texture_count": len(textures),
        "image_count": len(images),
        "has_texcoord_0": has_uv,
        "has_normal": has_normal,
        "has_tangent": has_tangent,
        "materials_with_normal_texture": mats_with_normal,
        "materials_with_occlusion_texture": mats_with_occlusion,
        "materials_with_albedo_texture": mats_with_albedo,
        "materials_with_mr_texture": mats_with_mr,
        "materials_with_shared_packed_orm": shared_orm_mats,
        "socket_count": len(socket_nodes),
        "socket_names": [str(n.get("name") or "") for n in socket_nodes],
        "missing_sockets": missing_sockets,
        "missing_components": missing_components,
        "transforms_finite": transforms_finite,
        "optimization_note": (
            "Static decimated baking proxy for Phase 5A.1 normal/UV/Godot smoke validation — "
            "NOT animation-ready quad retopology (Phase 7)."
        ),
    }


_VERIFY_GD = r"""extends SceneTree

func _init():
	var glb_path = "res://asset.glb"
	var res = ResourceLoader.load(glb_path)
	if res == null:
		print("FORGE3D_GODOT_JSON:" + JSON.stringify({"ok": false, "error": "ResourceLoader.load returned null"}))
		quit(2)
		return
	var inst = res.instantiate()
	var meshes = 0
	var mesh_names = []
	var mat_names = []
	var sockets = []
	var mats_total = 0
	var mats_albedo = 0
	var mats_normal = 0
	var mats_roughness = 0
	var mats_metallic = 0
	var mats_ao = 0
	var total_tris = 0
	var has_uvs = false
	var has_normals = false
	var has_tangents = false
	var normal_scales = []
	var ao_light_affects = []
	var stack = [inst]
	while stack.size() > 0:
		var node = stack.pop_back()
		var nname = str(node.name)
		if nname.begins_with("Socket_"):
			sockets.append(nname)
		if node is MeshInstance3D:
			var mi = node as MeshInstance3D
			if mi.mesh != null:
				meshes += 1
				mesh_names.append(nname)
				var sc = mi.mesh.get_surface_count()
				for si in range(sc):
					var arrs = mi.mesh.surface_get_arrays(si)
					if arrs.size() > Mesh.ARRAY_INDEX and arrs[Mesh.ARRAY_INDEX] != null:
						total_tris += int(arrs[Mesh.ARRAY_INDEX].size() / 3)
					elif arrs.size() > Mesh.ARRAY_VERTEX and arrs[Mesh.ARRAY_VERTEX] != null:
						total_tris += int(arrs[Mesh.ARRAY_VERTEX].size() / 3)
					if arrs.size() > Mesh.ARRAY_TEX_UV and arrs[Mesh.ARRAY_TEX_UV] != null and arrs[Mesh.ARRAY_TEX_UV].size() > 0:
						has_uvs = true
					if arrs.size() > Mesh.ARRAY_NORMAL and arrs[Mesh.ARRAY_NORMAL] != null and arrs[Mesh.ARRAY_NORMAL].size() > 0:
						has_normals = true
					if arrs.size() > Mesh.ARRAY_TANGENT and arrs[Mesh.ARRAY_TANGENT] != null and arrs[Mesh.ARRAY_TANGENT].size() > 0:
						has_tangents = true
					var mat = mi.mesh.surface_get_material(si)
					if mat is BaseMaterial3D:
						mats_total += 1
						mat_names.append(str(mat.resource_name))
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
						normal_scales.append(snappedf(mat.normal_scale, 0.001))
						ao_light_affects.append(snappedf(mat.ao_light_affect, 0.001))
		for ch in node.get_children():
			stack.append(ch)
	inst.free()
	var out = {
		"ok": meshes > 0,
		"meshes": meshes,
		"mesh_names": mesh_names,
		"sockets": sockets,
		"mats_total": mats_total,
		"mat_names": mat_names,
		"mats_albedo": mats_albedo,
		"mats_normal": mats_normal,
		"mats_roughness": mats_roughness,
		"mats_metallic": mats_metallic,
		"mats_ao": mats_ao,
		"total_tris": total_tris,
		"has_uvs": has_uvs,
		"has_normals": has_normals,
		"has_tangents": has_tangents,
		"normal_scales": normal_scales,
		"ao_light_affects": ao_light_affects,
	}
	print("FORGE3D_GODOT_JSON:" + JSON.stringify(out))
	quit(0)
"""


_RENDER_SHOTS_GD = r"""extends Node3D

var cfg = {}
var views = []
var idx = 0
var frames_wait = 0
var cam: Camera3D
var out_dir = ""
var target = Vector3.ZERO
var dist = 2.0

var inst: Node3D
var base_xforms = {}

func _ready():
	var f = FileAccess.open("res://render_cfg.json", FileAccess.READ)
	cfg = JSON.parse_string(f.get_as_text())
	f.close()
	views = cfg["views"]
	out_dir = cfg["out_dir"]
	var res_sz = int(cfg["resolution"])
	get_window().size = Vector2i(res_sz, res_sz)

	var env = Environment.new()
	var neutral_mode = bool(cfg.get("neutral_calibrated", false))
	if neutral_mode:
		# Calibrated neutral inspection studio matched to Blender neutral_calibrated (#3A3E46 backdrop + sky IBL + AgX!)
		# Matched energies verified directly against Blender EEVEE foreground & 4-sphere swatch luminance.
		var sky_mat = ProceduralSkyMaterial.new()
		sky_mat.sky_top_color = Color(0.42, 0.44, 0.48, 1.0)
		sky_mat.sky_horizon_color = Color(0.52, 0.54, 0.58, 1.0)
		sky_mat.ground_horizon_color = Color(0.34, 0.36, 0.40, 1.0)
		sky_mat.ground_bottom_color = Color(0.24, 0.26, 0.29, 1.0)
		sky_mat.sky_energy_multiplier = 0.82
		sky_mat.ground_energy_multiplier = 0.72
		var sky = Sky.new()
		sky.sky_material = sky_mat
		env.background_mode = Environment.BG_COLOR
		env.background_color = Color(0.227, 0.243, 0.275, 1.0)
		env.sky = sky
		env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
		env.ambient_light_sky_contribution = 1.0
		env.ambient_light_energy = 0.48
		env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
		env.tonemap_mode = Environment.TONE_MAPPER_AGX if ("TONE_MAPPER_AGX" in env) else Environment.TONE_MAPPER_FILMIC
		env.tonemap_exposure = 0.76
	else:
		env.background_mode = Environment.BG_COLOR
		env.background_color = Color(0.11, 0.12, 0.15, 1.0)
		env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
		env.ambient_light_color = Color(0.86, 0.90, 0.96, 1.0)
		env.ambient_light_energy = 0.55
		env.tonemap_mode = Environment.TONE_MAPPER_ACES
		env.tonemap_exposure = 1.0
	var we = WorldEnvironment.new()
	we.environment = env
	add_child(we)

	# 3-point sculptural lighting (calibrated irradiance & angles matched to Blender neutral_calibrated)
	var key = DirectionalLight3D.new()
	key.light_energy = 0.92 if neutral_mode else 1.85
	key.light_color = Color(1.0, 0.99, 0.98) if neutral_mode else Color(1.0, 0.98, 0.95)
	key.rotation_degrees = Vector3(-34.0, 32.0, 0.0) if neutral_mode else Vector3(-42.0, 32.0, 0.0)
	key.shadow_enabled = true
	add_child(key)

	var fill = DirectionalLight3D.new()
	fill.light_energy = 0.40 if neutral_mode else 0.78
	fill.light_color = Color(0.96, 0.98, 1.0) if neutral_mode else Color(0.88, 0.93, 1.0)
	fill.rotation_degrees = Vector3(-28.0, -45.0, 0.0) if neutral_mode else Vector3(-30.0, -45.0, 0.0)
	add_child(fill)

	var rim = DirectionalLight3D.new()
	rim.light_energy = 0.34 if neutral_mode else 0.95
	rim.light_color = Color(0.99, 0.99, 1.0) if neutral_mode else Color(0.95, 0.97, 1.0)
	rim.rotation_degrees = Vector3(-26.0, 152.0, 0.0) if neutral_mode else Vector3(-24.0, 152.0, 0.0)
	add_child(rim)

	var packed = ResourceLoader.load("res://asset.glb")
	inst = packed.instantiate()
	add_child(inst)

	# Snapshot initial local transforms for clean per-view articulation
	var stk_b = [inst]
	while stk_b.size() > 0:
		var nb = stk_b.pop_back()
		if nb is Node3D:
			base_xforms[nb] = nb.transform
		for chb in nb.get_children():
			stk_b.append(chb)

	# Compute combined world AABB across all MeshInstance3D nodes (closed rest pose)
	var first = true
	var aabb = AABB()
	var stk2 = [inst]
	while stk2.size() > 0:
		var nd2 = stk2.pop_back()
		if nd2 is MeshInstance3D:
			var mi = nd2 as MeshInstance3D
			if mi.mesh != null:
				var ba = mi.global_transform * mi.mesh.get_aabb()
				if first:
					aabb = ba
					first = false
				else:
					aabb = aabb.merge(ba)
		for ch2 in nd2.get_children():
			stk2.append(ch2)

	target = aabb.position + aabb.size * 0.5
	var extent = max(aabb.size.x, max(aabb.size.y, aabb.size.z))
	if extent < 0.05:
		extent = 1.0
	dist = extent * 2.05

	if bool(cfg.get("include_calibration_swatches", false)):
		var r = extent * 0.042
		var specs = [
			[Color(0.04, 0.04, 0.04), 0.0, 0.85],
			[Color(0.18, 0.18, 0.18), 0.0, 0.85],
			[Color(0.90, 0.90, 0.90), 0.0, 0.85],
			[Color(0.90, 0.90, 0.90), 1.0, 0.15],
		]
		for si in range(specs.size()):
			var sp = MeshInstance3D.new()
			var sm = SphereMesh.new()
			sm.radius = r
			sm.height = r * 2.0
			var mat = StandardMaterial3D.new()
			mat.albedo_color = specs[si][0]
			mat.metallic = specs[si][1]
			mat.roughness = specs[si][2]
			sm.material = mat
			sp.mesh = sm
			sp.position = target + Vector3(extent * 0.18 + si * r * 2.4, -extent * 0.44, extent * 0.18)
			add_child(sp)

	cam = Camera3D.new()
	cam.fov = 34.0
	cam.near = 0.01
	cam.far = dist * 20.0
	add_child(cam)
	cam.make_current()
	_place_camera(views[0])

func _apply_articulation(art):
	for nd in base_xforms.keys():
		nd.transform = base_xforms[nd]
	if art == null or art.size() == 0:
		return
	for nd in base_xforms.keys():
		for k in art.keys():
			if str(nd.name).to_lower() == str(k).to_lower():
				var spec = art[k]
				var degs = spec["euler_deg"]
				var rot = Basis.from_euler(Vector3(deg_to_rad(degs[0]), deg_to_rad(degs[1]), deg_to_rad(degs[2])))
				var t_orig = base_xforms[nd]
				if spec.has("pivot"):
					var piv = Vector3(spec["pivot"][0], spec["pivot"][1], spec["pivot"][2])
					nd.transform = Transform3D(rot, piv - rot * piv) * t_orig
				else:
					# Local rotation directly about node/socket origin!
					nd.transform = Transform3D(t_orig.basis * rot, t_orig.origin)

func _place_camera(vspec):
	# Reset & apply per-view articulation (so 'front' stays closed while 'interior' opens lid!)
	_apply_articulation(vspec.get("articulation", cfg.get("articulation", {})))
	# Note: Godot glTF import is Y-up with Blender front (-Y) mapped to Godot +Z, left (+X) to +X!
	var vname = str(vspec["name"])
	var t = target
	var d = dist
	if vspec.has("target"):
		t = Vector3(vspec["target"][0], vspec["target"][1], vspec["target"][2])
	if vspec.has("dist_scale"):
		d = dist * float(vspec["dist_scale"])
	var eye = t + Vector3(0.0, 0.0, d)
	if vname == "front":
		eye = t + Vector3(0.0, d * 0.06, d)
	elif vname == "back":
		eye = t + Vector3(0.0, d * 0.06, -d)
	elif vname == "left":
		eye = t + Vector3(d, d * 0.06, 0.0)
	elif vname == "right":
		eye = t + Vector3(-d, d * 0.06, 0.0)
	elif vname == "front_left_3q":
		eye = t + Vector3(d * 0.62, d * 0.30, d * 0.72)
	elif vname == "front_right_3q":
		eye = t + Vector3(-d * 0.62, d * 0.30, d * 0.72)
	elif vname == "rear_left_3q":
		eye = t + Vector3(d * 0.62, d * 0.30, -d * 0.72)
	elif vname == "rear_right_3q":
		eye = t + Vector3(-d * 0.62, d * 0.30, -d * 0.72)
	elif vname == "elevated_3q":
		eye = t + Vector3(d * 0.52, d * 0.60, d * 0.62)
	elif vname == "low_angle_3q":
		eye = t + Vector3(-d * 0.54, -d * 0.24, d * 0.72)
	elif vname == "gameplay_distance":
		eye = t + Vector3(d * 1.10, d * 0.68, d * 1.38)
	elif vname == "closeup":
		eye = t + Vector3(d * 0.25, d * 0.12, d * 0.92)
	elif vname == "interior":
		eye = t + Vector3(d * 0.48, d * 0.68, d * 0.78)
	cam.look_at_from_position(eye, t, Vector3.UP)

func _process(_delta):
	frames_wait += 1
	if frames_wait < 6:
		return
	var vname = str(views[idx]["name"])
	var img = get_viewport().get_texture().get_image()
	var save_path = out_dir + "/" + vname + ".png"
	img.save_png(save_path)
	print("FORGE3D_GODOT_SHOT:" + vname + ":" + str(img.get_width()) + "x" + str(img.get_height()))
	idx += 1
	if idx >= views.size():
		get_tree().quit(0)
		return
	frames_wait = 0
	_place_camera(views[idx])
"""


def run_godot_headless_import_smoke(
    glb_path: str | Path,
    godot_exe: str | Path | None = None,
    *,
    expected_sockets: list[str] | None = None,
    expected_components: list[str] | None = None,
    timeout: float = 120.0,
) -> GodotImportVerification:
    """Run structural glTF audit + optional real headless Godot 4.x import verification."""
    t0 = time.perf_counter()
    p = Path(glb_path).resolve()
    struct = verify_baked_glb_structural(
        p,
        expected_sockets=expected_sockets,
        expected_components=expected_components,
    )
    res = GodotImportVerification(
        glb_path=str(p),
        structural_glb_ok=bool(struct["structural_glb_ok"]),
        structural_report=struct,
        godot_executable=str(godot_exe) if godot_exe else "",
    )
    if not godot_exe or not Path(godot_exe).exists():
        res.elapsed_seconds = round(time.perf_counter() - t0, 3)
        return res

    gexe = Path(godot_exe).resolve()
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        vp = subprocess.run([str(gexe), "--version"], capture_output=True, text=True, timeout=15.0, creationflags=cflags)
        res.godot_version = vp.stdout.strip().splitlines()[0] if vp.stdout.strip() else ""
    except Exception:
        res.godot_version = ""

    with tempfile.TemporaryDirectory(prefix="forge3d_godot_smoke_") as tmp:
        tdir = Path(tmp)
        (tdir / "project.godot").write_text(
            "[application]\nconfig/name=\"Forge3D_ImportSmoke\"\nconfig/features=PackedStringArray(\"4.7\")\n",
            encoding="utf-8",
        )
        shutil.copy2(p, tdir / "asset.glb")
        (tdir / "verify_import.gd").write_text(_VERIFY_GD, encoding="utf-8")

        res.godot_engine_import_tested = True
        try:
            imp = subprocess.run(
                [str(gexe), "--headless", "--path", str(tdir), "--import", "--quit"],
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=cflags,
            )
            chk = subprocess.run(
                [str(gexe), "--headless", "--path", str(tdir), "--script", "res://verify_import.gd", "--quit"],
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=cflags,
            )
            combined_out = (imp.stdout + "\n" + imp.stderr + "\n" + chk.stdout + "\n" + chk.stderr).strip()
            res.godot_stdout_tail = "\n".join(combined_out.splitlines()[-25:])

            errors: list[str] = []
            for ln in (chk.stderr + "\n" + imp.stderr).splitlines():
                ls = ln.strip()
                if ls.startswith("ERROR:") or "Failed to load" in ls:
                    errors.append(ls)

            payload_line = next(
                (ln for ln in chk.stdout.splitlines() if ln.startswith("FORGE3D_GODOT_JSON:")),
                "",
            )
            if payload_line:
                data = json.loads(payload_line.split("FORGE3D_GODOT_JSON:", 1)[1])
                res.imported_mesh_count = int(data.get("meshes", 0))
                res.imported_mesh_names = [str(s) for s in (data.get("mesh_names") or [])]
                res.imported_socket_names = [str(s) for s in (data.get("sockets") or [])]
                res.imported_material_count = int(data.get("mats_total", 0))
                res.imported_material_names = [str(s) for s in (data.get("mat_names") or [])]
                res.imported_materials_with_albedo = int(data.get("mats_albedo", 0))
                res.imported_materials_with_normal = int(data.get("mats_normal", 0))
                res.imported_materials_with_roughness = int(data.get("mats_roughness", 0))
                res.imported_materials_with_metallic = int(data.get("mats_metallic", 0))
                res.imported_materials_with_ao = int(data.get("mats_ao", 0))
                res.imported_triangle_count = int(data.get("total_tris", 0))
                res.imported_has_uvs = bool(data.get("has_uvs", False))
                res.imported_has_normals = bool(data.get("has_normals", False))
                res.imported_has_tangents = bool(data.get("has_tangents", False))
                sock_ok = all(
                    (s if s.startswith("Socket_") else f"Socket_{s}") in res.imported_socket_names
                    for s in (expected_sockets or [])
                )
                res.godot_engine_import_ok = bool(data.get("ok")) and sock_ok and imp.returncode == 0 and chk.returncode == 0
                if not sock_ok:
                    errors.append(f"Missing expected sockets in Godot import: {expected_sockets}")
            else:
                res.godot_engine_import_ok = False
                errors.append(f"No FORGE3D_GODOT_JSON marker (imp_rc={imp.returncode}, chk_rc={chk.returncode})")
            res.godot_errors = errors
        except subprocess.TimeoutExpired:
            res.godot_engine_import_ok = False
            res.godot_errors = [f"Godot headless import timed out after {timeout}s"]

    res.elapsed_seconds = round(time.perf_counter() - t0, 3)
    return res


def render_godot_pbr_screenshots(
    glb_path: str | Path,
    godot_exe: str | Path,
    out_dir: str | Path,
    *,
    views: list[dict[str, Any]] | None = None,
    resolution: int = 768,
    articulation_godot_yup: dict[str, dict[str, Any]] | None = None,
    neutral_calibrated: bool = False,
    include_calibration_swatches: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Capture real in-engine Godot 4.7.2 Vulkan Forward+ PBR screenshots of a textured GLB."""
    t0 = time.perf_counter()
    p = Path(glb_path).resolve()
    gexe = Path(godot_exe).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        raise FileNotFoundError(f"GLB not found: {p}")
    if not gexe.exists():
        return {"ok": False, "error": f"Godot executable not found: {gexe}", "screenshots": {}, "backend": ""}

    view_list = views or [
        {"name": "front"},
        {"name": "front_left_3q"},
        {"name": "back"},
    ]
    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    screenshots: dict[str, str] = {}
    errors: list[str] = []
    backend = ""

    with tempfile.TemporaryDirectory(prefix="forge3d_godot_shot_") as tmp:
        tdir = Path(tmp)
        (tdir / "project.godot").write_text(
            "[application]\n"
            "config/name=\"Forge3D_PBRShot\"\n"
            "run/main_scene=\"res://main.tscn\"\n"
            "config/features=PackedStringArray(\"4.7\")\n"
            "[display]\n"
            f"window/size/viewport_width={int(resolution)}\n"
            f"window/size/viewport_height={int(resolution)}\n"
            "window/subwindows/embed_subwindows=true\n",
            encoding="utf-8",
        )
        (tdir / "main.tscn").write_text(
            "[gd_scene load_steps=2 format=3]\n"
            "[ext_resource type=\"Script\" path=\"res://main.gd\" id=\"1\"]\n"
            "[node name=\"Main\" type=\"Node3D\"]\n"
            "script = ExtResource(\"1\")\n",
            encoding="utf-8",
        )
        (tdir / "main.gd").write_text(_RENDER_SHOTS_GD, encoding="utf-8")
        (tdir / "render_cfg.json").write_text(
            json.dumps(
                {
                    "views": view_list,
                    "out_dir": str(odir).replace("\\", "/"),
                    "resolution": int(resolution),
                    "articulation": articulation_godot_yup or {},
                    "neutral_calibrated": bool(neutral_calibrated),
                    "include_calibration_swatches": bool(include_calibration_swatches),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        shutil.copy2(p, tdir / "asset.glb")

        try:
            imp = subprocess.run(
                [str(gexe), "--headless", "--path", str(tdir), "--import", "--quit"],
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=cflags,
            )
            ren = subprocess.run(
                [str(gexe), "--path", str(tdir), "--rendering-driver", "vulkan", "--position", "-2000,-2000"],
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=cflags,
            )
            combined = ren.stdout + "\n" + ren.stderr
            for ln in combined.splitlines():
                ls = ln.strip()
                if "Vulkan" in ls and not backend:
                    backend = ls
                if ls.startswith("ERROR:") or ls.startswith("SCRIPT ERROR:"):
                    errors.append(ls)
            for vs in view_list:
                sp = odir / f"{vs['name']}.png"
                if sp.exists() and sp.stat().st_size > 1000:
                    screenshots[str(vs["name"])] = str(sp)
            ok = (imp.returncode == 0) and (ren.returncode == 0) and (len(screenshots) == len(view_list))
        except subprocess.TimeoutExpired:
            ok = False
            errors.append(f"Godot screenshot capture timed out after {timeout}s")

    return {
        "ok": ok,
        "backend": backend or "Godot Vulkan Forward+",
        "screenshots": screenshots,
        "errors": errors,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
