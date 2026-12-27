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
	var sockets = []
	var mats_normal = 0
	var has_uvs = false
	var has_normals = false
	var has_tangents = false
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
				var sc = mi.mesh.get_surface_count()
				for si in range(sc):
					var arrs = mi.mesh.surface_get_arrays(si)
					if arrs.size() > Mesh.ARRAY_TEX_UV and arrs[Mesh.ARRAY_TEX_UV] != null and arrs[Mesh.ARRAY_TEX_UV].size() > 0:
						has_uvs = true
					if arrs.size() > Mesh.ARRAY_NORMAL and arrs[Mesh.ARRAY_NORMAL] != null and arrs[Mesh.ARRAY_NORMAL].size() > 0:
						has_normals = true
					if arrs.size() > Mesh.ARRAY_TANGENT and arrs[Mesh.ARRAY_TANGENT] != null and arrs[Mesh.ARRAY_TANGENT].size() > 0:
						has_tangents = true
					var mat = mi.mesh.surface_get_material(si)
					if mat is BaseMaterial3D:
						if mat.normal_enabled and mat.normal_texture != null:
							mats_normal += 1
		for ch in node.get_children():
			stack.append(ch)
	inst.free()
	var out = {
		"ok": meshes > 0,
		"meshes": meshes,
		"sockets": sockets,
		"mats_normal": mats_normal,
		"has_uvs": has_uvs,
		"has_normals": has_normals,
		"has_tangents": has_tangents,
	}
	print("FORGE3D_GODOT_JSON:" + JSON.stringify(out))
	quit(0)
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
                res.imported_socket_names = [str(s) for s in (data.get("sockets") or [])]
                res.imported_materials_with_normal = int(data.get("mats_normal", 0))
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
