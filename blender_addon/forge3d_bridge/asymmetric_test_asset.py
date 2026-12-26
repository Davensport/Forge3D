"""Asymmetric procedural Blender test asset and 4-view orthographic reference renderer.

Used in Phase 2 to verify multiview left/right orientation conventions without
accidentally mirroring generated 3D geometry.

Anatomical & Blender coordinate convention (Subject faces -Y):
  - Front: Camera at (0, -D, Zc) looking +Y
  - Back:  Camera at (0, +D, Zc) looking -Y
  - Left:  Subject's Anatomical LEFT (+X) — Camera at (+D, 0, Zc) looking -X
  - Right: Subject's Anatomical RIGHT (-X) — Camera at (-D, 0, Zc) looking +X

Distinct asymmetric features:
  - Front (-Y): pointed cobalt-blue prow cone jutting forward
  - Back (+Y): tall crimson-red dorsal fin ridge
  - Left (+X, Subject's Left): long bright emerald/teal horizontal cannon cylinder
  - Right (-X, Subject's Right): low compact amber shield plate
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .geometry_ops import (
    deselect_all,
    ensure_object_mode,
    get_mesh_objects,
    get_or_create_pbr_material,
    inspect_scene_mesh_stats,
    recalculate_mesh_normals,
    reset_scene,
    set_smooth_shading,
)


def _make_mesh_object(name: str, bm: bmesh.types.BMesh, mat: bpy.types.Material) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth_shading(obj)
    recalculate_mesh_normals(obj)
    return obj


def create_asymmetric_test_asset() -> dict[str, Any]:
    """Create the unmistakable asymmetric totem mesh centered near origin."""
    reset_scene()

    mat_body = get_or_create_pbr_material("Mat_AsymBody", (0.72, 0.74, 0.78, 1.0), metallic=0.1, roughness=0.55)
    mat_front = get_or_create_pbr_material("Mat_AsymFront_Blue", (0.18, 0.48, 0.88, 1.0), metallic=0.1, roughness=0.45)
    mat_back = get_or_create_pbr_material("Mat_AsymBack_Red", (0.86, 0.22, 0.24, 1.0), metallic=0.1, roughness=0.45)
    mat_left = get_or_create_pbr_material("Mat_AsymLeft_Green", (0.16, 0.78, 0.56, 1.0), metallic=0.2, roughness=0.4)
    mat_right = get_or_create_pbr_material("Mat_AsymRight_Amber", (0.90, 0.64, 0.16, 1.0), metallic=0.2, roughness=0.45)

    # Central torso block with rounded head dome
    bm_body = bmesh.new()
    try:
        bmesh.ops.create_cube(bm_body, size=1.0, matrix=Matrix.Translation((0.0, 0.0, 0.45)) @ Matrix.Diagonal((0.46, 0.42, 0.72, 1.0)))
        bmesh.ops.create_uvsphere(bm_body, u_segments=24, v_segments=16, radius=0.22, matrix=Matrix.Translation((0.0, 0.0, 0.94)))
        _make_mesh_object("AsymTest_Body", bm_body, mat_body)
    finally:
        bm_body.free()

    # Front (-Y): cobalt-blue forward nose/prow cone
    bm_front = bmesh.new()
    try:
        rot = Euler((math.radians(90.0), 0.0, 0.0)).to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_front,
            cap_ends=True,
            cap_tris=False,
            segments=24,
            radius1=0.14,
            radius2=0.025,
            depth=0.40,
            matrix=Matrix.Translation((0.0, -0.38, 0.55)) @ rot,
        )
        _make_mesh_object("AsymTest_FrontProw", bm_front, mat_front)
    finally:
        bm_front.free()

    # Back (+Y): tall crimson-red dorsal fin
    bm_back = bmesh.new()
    try:
        bmesh.ops.create_cube(
            bm_back,
            size=1.0,
            matrix=Matrix.Translation((0.0, 0.34, 0.76)) @ Matrix.Diagonal((0.12, 0.30, 0.62, 1.0)),
        )
        _make_mesh_object("AsymTest_BackDorsalFin", bm_back, mat_back)
    finally:
        bm_back.free()

    # Subject's Anatomical LEFT (+X): long emerald/teal horizontal cannon arm
    bm_left = bmesh.new()
    try:
        rot = Euler((0.0, math.radians(90.0), 0.0)).to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm_left,
            cap_ends=True,
            cap_tris=False,
            segments=24,
            radius1=0.09,
            radius2=0.075,
            depth=0.68,
            matrix=Matrix.Translation((0.54, 0.0, 0.60)) @ rot,
        )
        _make_mesh_object("AsymTest_LeftCannonArm", bm_left, mat_left)
    finally:
        bm_left.free()

    # Subject's Anatomical RIGHT (-X): low compact amber shield plate
    bm_right = bmesh.new()
    try:
        bmesh.ops.create_cube(
            bm_right,
            size=1.0,
            matrix=Matrix.Translation((-0.34, 0.0, 0.28)) @ Matrix.Diagonal((0.18, 0.44, 0.34, 1.0)),
        )
        _make_mesh_object("AsymTest_RightLowShield", bm_right, mat_right)
    finally:
        bm_right.free()

    ensure_object_mode()
    deselect_all()
    for obj in get_mesh_objects():
        obj.select_set(True)
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    return {
        "created": True,
        "ground_truth_features": {
            "front_neg_y": "Blue pointed prow cone (-Y)",
            "back_pos_y": "Red tall dorsal fin (+Y)",
            "left_pos_x": "Green long horizontal cannon arm (+X, anatomical left)",
            "right_neg_x": "Amber low compact shield plate (-X, anatomical right)",
        },
        "stats": inspect_scene_mesh_stats(),
    }


def _scene_bounds() -> tuple[Vector, Vector]:
    meshes = get_mesh_objects()
    if not meshes:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    mn = Vector((float("inf"), float("inf"), float("inf")))
    mx = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
    return mn, mx


def render_orthographic_references(output_dir: str, resolution: int = 1024) -> dict[str, Any]:
    """Render transparent RGBA orthographic front, back, left, and right PNGs of the scene."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    mn, mx = _scene_bounds()
    center = (mn + mx) * 0.5
    size = mx - mn
    max_dim = max(size.x, size.y, size.z, 0.2)
    dist = max_dim * 3.0
    ortho_scale = max_dim * 1.28

    # Save previous scene camera & render settings
    prev_cam = scene.camera
    prev_engine = scene.render.engine
    prev_x = scene.render.resolution_x
    prev_y = scene.render.resolution_y
    prev_pct = scene.render.resolution_percentage
    prev_trans = scene.render.film_transparent
    prev_fmt = scene.render.image_settings.file_format
    prev_mode = scene.render.image_settings.color_mode

    temp_objs: list[bpy.types.Object] = []
    rendered: dict[str, str] = {}

    try:
        scene.render.engine = "BLENDER_EEVEE"
        scene.render.resolution_x = int(resolution)
        scene.render.resolution_y = int(resolution)
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

        # Add clean neutral 3-point sun lights
        for idx, (energy, rot_deg) in enumerate(
            (
                (2.6, (50, 0, 35)),
                (1.6, (55, 0, -145)),
                (1.4, (75, 0, 125)),
            )
        ):
            ldata = bpy.data.lights.new(f"_ForgeRefSun_{idx}", type="SUN")
            ldata.energy = energy
            lobj = bpy.data.objects.new(f"_ForgeRefSun_{idx}", ldata)
            lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
            scene.collection.objects.link(lobj)
            temp_objs.append(lobj)

        # Ensure ambient world light is gentle and non-zero
        if scene.world is None:
            scene.world = bpy.data.worlds.new("_ForgeRefWorld")
        if getattr(scene.world, "node_tree", None) is not None:
            bg = scene.world.node_tree.nodes.get("Background")
            if bg:
                bg.inputs["Strength"].default_value = 0.7

        cdata = bpy.data.cameras.new("_ForgeRefOrthoCam")
        cdata.type = "ORTHO"
        cdata.ortho_scale = ortho_scale
        cdata.clip_start = 0.01
        cdata.clip_end = dist * 4.0
        cobj = bpy.data.objects.new("_ForgeRefOrthoCam", cdata)
        scene.collection.objects.link(cobj)
        temp_objs.append(cobj)
        scene.camera = cobj

        views = {
            "front": ((center.x, center.y - dist, center.z), (90.0, 0.0, 0.0)),
            "back": ((center.x, center.y + dist, center.z), (90.0, 0.0, 180.0)),
            "left": ((center.x + dist, center.y, center.z), (90.0, 0.0, 90.0)),
            "right": ((center.x - dist, center.y, center.z), (90.0, 0.0, -90.0)),
        }
        for view_key, (loc, rot_deg) in views.items():
            cobj.location = loc
            cobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
            target_file = out / f"{view_key}.png"
            scene.render.filepath = str(target_file)
            bpy.ops.render.render(write_still=True)
            rendered[view_key] = str(target_file)
    finally:
        scene.camera = prev_cam
        for obj in temp_objs:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
        scene.render.engine = prev_engine
        scene.render.resolution_x = prev_x
        scene.render.resolution_y = prev_y
        scene.render.resolution_percentage = prev_pct
        scene.render.film_transparent = prev_trans
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_mode = prev_mode

    return {
        "output_dir": str(out),
        "resolution": int(resolution),
        "views": rendered,
        "bounds_min": [round(v, 4) for v in mn],
        "bounds_max": [round(v, 4) for v in mx],
    }
