"""Progressive 8-step Medieval Potion Bottle constructed with genuine Blender bmesh ops."""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .geometry_ops import (
    apply_modifier,
    deselect_all,
    ensure_object_mode,
    export_glb,
    get_or_create_pbr_material,
    inspect_scene_mesh_stats,
    recalculate_mesh_normals,
    reset_scene,
    set_smooth_shading,
)


STEP_LABELS: dict[int, str] = {
    1: "Curved apothecary glass flask (lathed bmesh profile + solidify)",
    2: "Glass fluting, molded foot rim & subdivision smoothing",
    3: "Inner glowing emerald elixir liquid with meniscus",
    4: "Forged brass neck bands & radial collar rivets",
    5: "Vertical shoulder clasps & belt suspension ring",
    6: "Hand-carved tapered cork stopper",
    7: "Crimped crimson wax collar & stamped front medallion seal",
    8: "Principled BSDF materials, normals & final validation",
}


def _link_object(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    set_smooth_shading(obj)
    return obj


def _lathe_profile(profile_rz: list[tuple[float, float]], segments: int = 48) -> bmesh.types.BMesh:
    bm = bmesh.new()
    verts = [bm.verts.new((r, 0.0, z)) for r, z in profile_rz]
    edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    bmesh.ops.spin(
        bm,
        geom=verts + edges,
        cent=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        angle=math.tau,
        steps=segments,
        use_merge=True,
    )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _make_torus_bmesh(major_r: float, minor_r: float, z: float, major_seg: int = 48, minor_seg: int = 16) -> bmesh.types.BMesh:
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(major_seg):
        theta = (i / major_seg) * math.tau
        ct, st = math.cos(theta), math.sin(theta)
        ring: list[bmesh.types.BMVert] = []
        for j in range(minor_seg):
            phi = (j / minor_seg) * math.tau
            r = major_r + minor_r * math.cos(phi)
            pz = z + minor_r * math.sin(phi)
            ring.append(bm.verts.new((r * ct, r * st, pz)))
        rings.append(ring)
    for i in range(major_seg):
        ni = (i + 1) % major_seg
        for j in range(minor_seg):
            nj = (j + 1) % minor_seg
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _assign_mat(obj: bpy.types.Object | None, mat: bpy.types.Material) -> None:
    if obj is None or obj.type != "MESH":
        return
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _step_1_flask_body(reset: bool = True) -> None:
    if reset:
        reset_scene()
    # Graceful curved medieval apothecary flask profile (radius, height in meters)
    profile = [
        (0.0, 0.012),    # concave kick center
        (0.025, 0.009),
        (0.052, 0.002),  # resting foot ring contact
        (0.064, 0.004),
        (0.078, 0.024),
        (0.102, 0.056),
        (0.118, 0.095),  # wide belly
        (0.119, 0.128),
        (0.108, 0.162),
        (0.085, 0.194),  # rounded shoulder
        (0.056, 0.218),
        (0.036, 0.236),  # neck transition
        (0.032, 0.264),  # neck waist
        (0.033, 0.296),
        (0.038, 0.318),
        (0.048, 0.330),  # flared pouring lip
        (0.050, 0.340),
        (0.044, 0.346),
    ]
    bm = _lathe_profile(profile, segments=48)
    try:
        flask = _link_object("Potion_GlassFlask", bm)
    finally:
        bm.free()

    # Give the glass flask realistic physical wall thickness
    solid = flask.modifiers.new(name="FlaskWallThickness", type="SOLIDIFY")
    solid.thickness = 0.0055
    solid.offset = -1.0
    solid.use_even_offset = True
    apply_modifier(flask, solid.name)
    recalculate_mesh_normals(flask)
    set_smooth_shading(flask)


def _step_2_glass_detailing() -> None:
    flask = bpy.data.objects.get("Potion_GlassFlask")
    if flask is None:
        _step_1_flask_body(reset=False)
        flask = bpy.data.objects["Potion_GlassFlask"]

    # Subtle blown-glass vertical fluting around the belly (z in [0.05, 0.18])
    bm = bmesh.new()
    try:
        bm.from_mesh(flask.data)
        for v in bm.verts:
            z = v.co.z
            r = math.hypot(v.co.x, v.co.y)
            if 0.045 < z < 0.185 and r > 0.075:
                angle = math.atan2(v.co.y, v.co.x)
                weight = math.sin(((z - 0.045) / 0.140) * math.pi)
                flute = 0.0028 * math.cos(angle * 16.0) * weight
                scale = (r + flute) / r
                v.co.x *= scale
                v.co.y *= scale
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(flask.data)
        flask.data.update()
    finally:
        bm.free()

    sub = flask.modifiers.new(name="FlaskSubsurf", type="SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifier(flask, sub.name)
    set_smooth_shading(flask)

    # Molded glass foot rim ring
    foot_bm = _make_torus_bmesh(major_r=0.062, minor_r=0.009, z=0.009, major_seg=48, minor_seg=14)
    try:
        _link_object("Potion_GlassFootRim", foot_bm)
    finally:
        foot_bm.free()


def _step_3_elixir_liquid() -> None:
    # Inner cavity liquid profile stopping at z=0.165 with gentle concave meniscus
    profile = [
        (0.0, 0.020),
        (0.045, 0.014),
        (0.068, 0.028),
        (0.092, 0.058),
        (0.107, 0.095),
        (0.108, 0.126),
        (0.097, 0.158),
        (0.094, 0.166),  # meniscus rim
        (0.068, 0.161),
        (0.035, 0.159),
        (0.0, 0.159),
    ]
    bm = _lathe_profile(profile, segments=40)
    try:
        _link_object("Potion_ElixirLiquid", bm)
    finally:
        bm.free()


def _step_4_neck_rings() -> None:
    # Two forged brass neck collar bands
    bm_bands = bmesh.new()
    try:
        for z_bot, z_top, r_in, r_out in (
            (0.242, 0.258, 0.0325, 0.0395),
            (0.292, 0.308, 0.0335, 0.0410),
        ):
            profile = [
                (r_in, z_bot),
                (r_out - 0.002, z_bot),
                (r_out, z_bot + 0.003),
                (r_out, z_top - 0.003),
                (r_out - 0.002, z_top),
                (r_in, z_top),
                (r_in, z_bot),
            ]
            sub = _lathe_profile(profile, segments=40)
            tmp_mesh = bpy.data.meshes.new("_tmp_ring")
            sub.to_mesh(tmp_mesh)
            sub.free()
            bm_bands.from_mesh(tmp_mesh)
            bpy.data.meshes.remove(tmp_mesh)

        # Radial decorative rivets/studs on both neck rings
        for z_c, r_stud in ((0.250, 0.0395), (0.300, 0.0410)):
            for i in range(8):
                ang = (i / 8.0) * math.tau
                x = math.cos(ang) * r_stud
                y = math.sin(ang) * r_stud
                mat = Matrix.Translation((x, y, z_c))
                bmesh.ops.create_icosphere(bm_bands, subdivisions=2, radius=0.0042, matrix=mat)

        _link_object("Potion_MetalNeckRings", bm_bands)
    finally:
        bm_bands.free()


def _step_5_shoulder_clasps() -> None:
    bm = bmesh.new()
    try:
        # Four arched forged-metal straps descending from lower neck ring over the shoulder
        strap_pts = [
            (0.0375, 0.250),
            (0.042, 0.236),
            (0.062, 0.218),
            (0.090, 0.194),
            (0.111, 0.163),
            (0.119, 0.140),
        ]
        half_w = 0.0065
        thick = 0.0040
        for s_idx in range(4):
            ang = s_idx * (math.pi * 0.5) + math.pi * 0.25
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca
            rings: list[list[bmesh.types.BMVert]] = []
            for r, z in strap_pts:
                c0 = bm.verts.new((r * ca - tx * half_w, r * sa - ty * half_w, z))
                c1 = bm.verts.new((r * ca + tx * half_w, r * sa + ty * half_w, z))
                c2 = bm.verts.new(((r + thick) * ca + tx * half_w, (r + thick) * sa + ty * half_w, z))
                c3 = bm.verts.new(((r + thick) * ca - tx * half_w, (r + thick) * sa - ty * half_w, z))
                rings.append([c0, c1, c2, c3])
            for k in range(len(rings) - 1):
                a, b = rings[k], rings[k + 1]
                for side in range(4):
                    ns = (side + 1) % 4
                    bm.faces.new((a[side], a[ns], b[ns], b[side]))
            bm.faces.new((rings[0][3], rings[0][2], rings[0][1], rings[0][0]))
            bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))

        # Side belt suspension ring attached at +X collar
        loop_bm = _make_torus_bmesh(major_r=0.020, minor_r=0.0038, z=0.0, major_seg=28, minor_seg=10)
        bmesh.ops.transform(
            loop_bm,
            matrix=Matrix.Translation((0.058, 0.0, 0.250)) @ Euler((math.pi * 0.5, 0.0, 0.0)).to_matrix().to_4x4(),
            verts=loop_bm.verts,
        )
        tmp = bpy.data.meshes.new("_tmp_loop")
        loop_bm.to_mesh(tmp)
        loop_bm.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

        _link_object("Potion_ShoulderClasps", bm)
    finally:
        bm.free()


def _step_6_cork_stopper() -> None:
    profile = [
        (0.0, 0.308),
        (0.026, 0.308),
        (0.029, 0.312),
        (0.033, 0.340),
        (0.038, 0.366),
        (0.037, 0.382),
        (0.031, 0.390),
        (0.016, 0.393),
        (0.0, 0.393),
    ]
    bm = _lathe_profile(profile, segments=32)
    try:
        # Deterministic organic hand-carved irregularity on the cork
        for v in bm.verts:
            if v.co.z > 0.315:
                ang = math.atan2(v.co.y, v.co.x)
                bump = 0.0011 * math.sin(ang * 7.0 + v.co.z * 90.0) + 0.0007 * math.cos(ang * 13.0 - v.co.z * 45.0)
                r = math.hypot(v.co.x, v.co.y)
                if r > 0.01:
                    scale = (r + bump) / r
                    v.co.x *= scale
                    v.co.y *= scale
        _link_object("Potion_CorkStopper", bm)
    finally:
        bm.free()


def _step_7_wax_seal() -> None:
    bm = bmesh.new()
    try:
        # Crimped crimson wax collar over the bottle lip and cork seam
        seg = 40
        rings = 5
        grid: list[list[bmesh.types.BMVert]] = []
        for ri in range(rings):
            t = ri / float(rings - 1)
            z_base = 0.346 - t * 0.034
            r_base = 0.044 + (0.009 if ri in (1, 2) else 0.004)
            row: list[bmesh.types.BMVert] = []
            for i in range(seg):
                ang = (i / seg) * math.tau
                drip = 0.0
                if ri == rings - 1:
                    drip = -0.012 * max(0.0, math.sin(ang * 5.0 + 0.6)) ** 2
                wobble = 0.0022 * math.cos(ang * 9.0 + ri)
                r = r_base + wobble
                row.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z_base + drip)))
            grid.append(row)
        for ri in range(rings - 1):
            for i in range(seg):
                ni = (i + 1) % seg
                bm.faces.new((grid[ri][i], grid[ri][ni], grid[ri + 1][ni], grid[ri + 1][i]))

        # Solidify collar inward/outward cleanly via temporary object
        wax_collar = _link_object("Potion_WaxSeal", bm)
    finally:
        bm.free()

    solid = wax_collar.modifiers.new(name="WaxThickness", type="SOLIDIFY")
    solid.thickness = 0.0045
    solid.offset = 1.0
    apply_modifier(wax_collar, solid.name)
    recalculate_mesh_normals(wax_collar)

    # Stamped wax medallion seal resting on the front shoulder (-Y faces camera Front)
    med_bm = bmesh.new()
    try:
        bmesh.ops.create_cone(
            med_bm,
            cap_ends=True,
            cap_tris=False,
            segments=28,
            radius1=0.026,
            radius2=0.022,
            depth=0.0085,
        )
        # Raised outer stamped rim
        rim_bm = _make_torus_bmesh(major_r=0.020, minor_r=0.0038, z=0.0042, major_seg=28, minor_seg=10)
        tmp = bpy.data.meshes.new("_tmp_wax_rim")
        rim_bm.to_mesh(tmp)
        rim_bm.free()
        med_bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

        rot = Euler((math.radians(52.0), 0.0, 0.0)).to_matrix().to_4x4()
        bmesh.ops.transform(
            med_bm,
            matrix=Matrix.Translation((0.0, -0.097, 0.180)) @ rot,
            verts=med_bm.verts,
        )
        med_obj = _link_object("Potion_WaxMedallion", med_bm)
    finally:
        med_bm.free()
    set_smooth_shading(med_obj)


def _step_8_materials_and_finalize() -> None:
    mat_glass = get_or_create_pbr_material(
        "Mat_MedievalGlass",
        base_color=(0.76, 0.90, 0.88, 0.36),
        metallic=0.0,
        roughness=0.08,
        transmission=0.92,
        ior=1.52,
        alpha=0.36,
        coat_weight=0.65,
    )
    mat_elixir = get_or_create_pbr_material(
        "Mat_ElixirLiquid",
        base_color=(0.08, 0.72, 0.56, 0.90),
        metallic=0.0,
        roughness=0.14,
        transmission=0.45,
        ior=1.34,
        alpha=0.90,
        emission_color=(0.10, 0.82, 0.62, 1.0),
        emission_strength=1.4,
    )
    mat_brass = get_or_create_pbr_material(
        "Mat_ForgedBrassRing",
        base_color=(0.74, 0.56, 0.28, 1.0),
        metallic=0.92,
        roughness=0.32,
        alpha=1.0,
    )
    mat_cork = get_or_create_pbr_material(
        "Mat_NaturalCork",
        base_color=(0.56, 0.40, 0.25, 1.0),
        metallic=0.0,
        roughness=0.88,
        alpha=1.0,
    )
    mat_wax = get_or_create_pbr_material(
        "Mat_CrimsonWax",
        base_color=(0.58, 0.11, 0.13, 1.0),
        metallic=0.0,
        roughness=0.38,
        coat_weight=0.35,
        alpha=1.0,
    )

    _assign_mat(bpy.data.objects.get("Potion_GlassFlask"), mat_glass)
    _assign_mat(bpy.data.objects.get("Potion_GlassFootRim"), mat_glass)
    _assign_mat(bpy.data.objects.get("Potion_ElixirLiquid"), mat_elixir)
    _assign_mat(bpy.data.objects.get("Potion_MetalNeckRings"), mat_brass)
    _assign_mat(bpy.data.objects.get("Potion_ShoulderClasps"), mat_brass)
    _assign_mat(bpy.data.objects.get("Potion_CorkStopper"), mat_cork)
    _assign_mat(bpy.data.objects.get("Potion_WaxSeal"), mat_wax)
    _assign_mat(bpy.data.objects.get("Potion_WaxMedallion"), mat_wax)

    ensure_object_mode()
    deselect_all()
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            recalculate_mesh_normals(obj)
            set_smooth_shading(obj)
            obj.select_set(True)
    if bpy.context.selected_objects:
        bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def execute_potion_step(step: int, preview_glb_path: str = "", reset_if_step_1: bool = True) -> dict[str, Any]:
    if step not in STEP_LABELS:
        raise ValueError(f"Invalid potion step {step}; expected 1..8.")

    if step == 1:
        _step_1_flask_body(reset=reset_if_step_1)
    elif step == 2:
        _step_2_glass_detailing()
    elif step == 3:
        _step_3_elixir_liquid()
    elif step == 4:
        _step_4_neck_rings()
    elif step == 5:
        _step_5_shoulder_clasps()
    elif step == 6:
        _step_6_cork_stopper()
    elif step == 7:
        _step_7_wax_seal()
    elif step == 8:
        _step_8_materials_and_finalize()

    glb_path = ""
    if preview_glb_path:
        info = export_glb(preview_glb_path, apply_modifiers=True)
        glb_path = info["path"]

    return {
        "step": step,
        "step_label": STEP_LABELS[step],
        "preview_glb_path": glb_path,
        "stats": inspect_scene_mesh_stats(),
    }
