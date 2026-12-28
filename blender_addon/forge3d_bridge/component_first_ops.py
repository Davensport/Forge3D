"""True Hierarchical Component-First Blender 5.2 builders & manipulation ops (zero pip deps).

STRICT RULE: Imports ONLY Python stdlib, `bpy`, `bmesh`, and `mathutils`.
Implements:
  - `reconstruct_component_first_wheeled`: clean wheelless cargo body (preserving original
    2K face winding & zero wheel remnants!) + true hierarchical wheel sub-assemblies
    (`Wooden_Rim`, `Iron_Tire`, `Hub_Assembly/{Hub_Barrel, Outer_Metal_Cap, Inner_Axle_Socket,
    Hub_Bands}`, `Spokes/Spoke_01..N` sharing ONE mesh datablock, `Fasteners/Tire_Rivet_01..M`
    sharing ONE mesh datablock, outward-facing cap & inward-facing axle socket on BOTH wheels!)
    + empty_parent.glb checkpoint.
  - `reconstruct_component_first_workbench`: clean empty tabletop/shelves (zero ghost bottles,
    zero duplicate mortar, zero cut-book brown remnants!) + real hollow sliding drawers with
    proud brass handles + independently constructed measured props (`Bottle/{Glass, Liquid, Cork}`,
    `Mortar/{Bowl, Pestle}`, `Open_Book/{Cover, Pages}`, `Candlestick/{Holder, Candle, Flame}`,
    `Rolled_Scroll`, `Lower_Chest`, `Lower_Books`) + empty_parent.glb checkpoint.
  - `reconstruct_component_first_weapon`: face-preserving hilt + fullered steel blade + gem.
  - `reconstruct_component_first_general`: general multi-component lid/body/hardware splitter.
  - `extract_single_component_glb`, `replace_component_in_assembly`,
    `make_component_unique_in_assembly`, `render_component_state_preview`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import fidelity_ops as fo
from . import geometry_ops
from . import modular_ops as mo


# ---------------------------------------------------------------------------
# Shared Hierarchical Helpers
# ---------------------------------------------------------------------------


def _make_empty_group(
    name: str,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    parent: bpy.types.Object | None = None,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    em = bpy.data.objects.new(name, None)
    em.empty_display_type = "PLAIN_AXES"
    em.empty_display_size = 0.05
    tgt = collection or bpy.context.scene.collection
    tgt.objects.link(em)
    if parent is not None:
        em.parent = parent
        em.matrix_parent_inverse = Matrix.Identity(4)
    em.location = Vector(location)
    return em


def _parent_keep_local(
    child: bpy.types.Object,
    parent: bpy.types.Object,
    local_loc: tuple[float, float, float] = (0.0, 0.0, 0.0),
    local_rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Identity(4)
    child.location = Vector(local_loc)
    child.rotation_euler = Euler(local_rot_euler, "XYZ")


def _build_single_mesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    mats: list[bpy.types.Material],
    collection: bpy.types.Collection,
    *,
    smooth: bool = True,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    if smooth:
        geometry_ops.set_smooth_shading(obj)
    return obj


def _build_reusable_spoke_mesh(
    name: str,
    *,
    spoke_len: float,
    spoke_w_hub: float,
    spoke_t_hub: float,
    wood_mat: bpy.types.Material,
    iron_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Create ONE sculpted octagonal chamfered spoke mesh pointing along +Z from z=0 to z=spoke_len."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    stations = [
        (0.00, spoke_t_hub * 0.96, spoke_w_hub * 0.96),
        (0.18, spoke_t_hub * 0.84, spoke_w_hub * 0.84),
        (0.55, spoke_t_hub * 0.72, spoke_w_hub * 0.72),
        (0.86, spoke_t_hub * 0.78, spoke_w_hub * 0.78),
        (1.00, spoke_t_hub * 0.88, spoke_w_hub * 0.86),
    ]
    rings = []
    for t_s, rx, ry in stations:
        zz = t_s * spoke_len
        pts = [
            (-rx * 0.60, -ry, zz), (rx * 0.60, -ry, zz),
            (rx, -ry * 0.60, zz), (rx, ry * 0.60, zz),
            (rx * 0.60, ry, zz), (-rx * 0.60, ry, zz),
            (-rx, ry * 0.60, zz), (-rx, -ry * 0.60, zz),
        ]
        rings.append([bm.verts.new(p) for p in pts])
    for si in range(len(rings) - 1):
        r0, r1 = rings[si], rings[si + 1]
        v0, v1 = stations[si][0] * 1.4, stations[si + 1][0] * 1.4
        for k in range(8):
            k2 = (k + 1) % 8
            f = bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
            f.material_index = 0
            f.loops[0][uv_layer].uv = (k / 8.0, v0)
            f.loops[1][uv_layer].uv = ((k + 1) / 8.0, v0)
            f.loops[2][uv_layer].uv = ((k + 1) / 8.0, v1)
            f.loops[3][uv_layer].uv = (k / 8.0, v1)
    bm.faces.new(list(reversed(rings[0]))).material_index = 0
    bm.faces.new(list(rings[-1])).material_index = 0
    # Crisp iron tenon collar near felloe end
    col_f = mo._add_bm_box(
        bm, (0.0, 0.0, spoke_len * 0.90),
        (spoke_t_hub * 1.56, spoke_w_hub * 1.60, max(0.014, spoke_len * 0.09)),
        mat_idx=1, bevel=0.002,
    )
    for f in col_f:
        if f.is_valid:
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, lp.vert.co.y * 3.0 + 0.5)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(wood_mat)
    me.materials.append(iron_mat)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    return me


def _build_reusable_rivet_mesh(
    name: str,
    *,
    radius: float,
    iron_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Create ONE parametric forged domed iron rivet with flattened washer base (axis = +Z)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    mo._add_bm_cyl(bm, (0.0, 0.0, radius * 0.16), radius * 1.15, radius * 1.05, radius * 0.32, segments=12, axis="Z", mat_idx=0)
    ret = bmesh.ops.create_icosphere(
        bm, subdivisions=2, radius=radius * 0.95,
        matrix=Matrix.Translation((0.0, 0.0, radius * 0.25)) @ Matrix.Diagonal((1.0, 1.0, 0.62, 1.0)),
    )
    mo._set_faces_mat(bm, list({f for v in ret["verts"] for f in v.link_faces}), 0)
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_layer].uv = (lp.vert.co.x * 20.0 + 0.5, lp.vert.co.y * 20.0 + 0.5)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(iron_mat)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    return me


def _build_hierarchical_wheel_subtree(
    wheel_name: str,
    *,
    side_sign_x: float,  # +1.0 for anatomical Left (+X outward cap), -1.0 for Right (-X outward cap)
    radius: float,
    width: float,
    spoke_count: int,
    rim_t: float,
    tire_t: float,
    hub_r: float,
    hmats: dict[str, bpy.types.Material],
    shared_spoke_mesh: bpy.types.Mesh,
    shared_rivet_mesh: bpy.types.Mesh,
    shared_rim_mesh: bpy.types.Mesh,
    shared_tire_mesh: bpy.types.Mesh,
    shared_hub_barrel_mesh: bpy.types.Mesh,
    shared_hub_bands_mesh: bpy.types.Mesh,
    shared_outer_cap_mesh: bpy.types.Mesh,
    shared_axle_socket_mesh: bpy.types.Mesh,
    collection: bpy.types.Collection,
    parent: bpy.types.Object,
    location: tuple[float, float, float],
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Construct an editable hierarchical wheel where cap always faces OUTWARD & socket INWARD."""
    root = _make_empty_group(wheel_name, location, parent=parent, collection=collection)
    all_objs: list[bpy.types.Object] = [root]

    r_wood_out = max(0.10, radius - tire_t)
    r_wood_in = max(hub_r * 1.45, r_wood_out - rim_t)
    hw = width * 0.5
    hub_len = width * 1.90

    obj_rim = bpy.data.objects.new(f"{wheel_name}_Wooden_Rim", shared_rim_mesh)
    collection.objects.link(obj_rim)
    _parent_keep_local(obj_rim, root)
    all_objs.append(obj_rim)

    obj_tire = bpy.data.objects.new(f"{wheel_name}_Iron_Tire", shared_tire_mesh)
    collection.objects.link(obj_tire)
    _parent_keep_local(obj_tire, root)
    all_objs.append(obj_tire)

    hub_grp = _make_empty_group(f"{wheel_name}_Hub_Assembly", parent=root, collection=collection)
    all_objs.append(hub_grp)

    obj_barrel = bpy.data.objects.new(f"{wheel_name}_Hub_Barrel", shared_hub_barrel_mesh)
    collection.objects.link(obj_barrel)
    _parent_keep_local(obj_barrel, hub_grp)
    all_objs.append(obj_barrel)

    obj_bands = bpy.data.objects.new(f"{wheel_name}_Hub_Bands", shared_hub_bands_mesh)
    collection.objects.link(obj_bands)
    _parent_keep_local(obj_bands, hub_grp)
    all_objs.append(obj_bands)

    # Outer forged metal dome cap ALWAYS faces outward (side_sign_x * +X)!
    cap_rot = (0.0, 0.0, 0.0) if side_sign_x > 0 else (0.0, 0.0, math.pi)
    obj_cap = bpy.data.objects.new(f"{wheel_name}_Outer_Metal_Cap", shared_outer_cap_mesh)
    collection.objects.link(obj_cap)
    _parent_keep_local(obj_cap, hub_grp, (side_sign_x * (hub_len * 0.50), 0.0, 0.0), cap_rot)
    all_objs.append(obj_cap)

    # Inner recessed axle socket ALWAYS faces inward toward cart centerline!
    sock_rot = (0.0, 0.0, 0.0) if side_sign_x > 0 else (0.0, 0.0, math.pi)
    obj_sock = bpy.data.objects.new(f"{wheel_name}_Inner_Axle_Socket", shared_axle_socket_mesh)
    collection.objects.link(obj_sock)
    _parent_keep_local(obj_sock, hub_grp, (-side_sign_x * (hub_len * 0.50), 0.0, 0.0), sock_rot)
    all_objs.append(obj_sock)

    # Spokes group: N individually selectable linked spoke instances!
    spokes_grp = _make_empty_group(f"{wheel_name}_Spokes", parent=root, collection=collection)
    all_objs.append(spokes_grp)
    r_sp_start = hub_r * 0.88
    for i in range(spoke_count):
        ang = (2.0 * math.pi * i) / spoke_count
        loc_s = (0.0, r_sp_start * math.cos(ang), r_sp_start * math.sin(ang))
        # Local +Z points radially outward along (0, cos(ang), sin(ang))
        rot_x = ang - math.pi * 0.5
        sp_obj = bpy.data.objects.new(f"{wheel_name}_Spoke_{i + 1:02d}", shared_spoke_mesh)
        collection.objects.link(sp_obj)
        _parent_keep_local(sp_obj, spokes_grp, loc_s, (rot_x, 0.0, 0.0))
        all_objs.append(sp_obj)

    # Fasteners group: individually selectable linked forged-iron rivet instances!
    fast_grp = _make_empty_group(f"{wheel_name}_Fasteners", parent=root, collection=collection)
    all_objs.append(fast_grp)
    for i in range(spoke_count * 2):
        ang = (2.0 * math.pi * i) / (spoke_count * 2)
        loc_t = (0.0, (radius - 0.001) * math.cos(ang), (radius - 0.001) * math.sin(ang))
        rv_t = bpy.data.objects.new(f"{wheel_name}_Tire_Rivet_{i + 1:02d}", shared_rivet_mesh)
        collection.objects.link(rv_t)
        _parent_keep_local(rv_t, fast_grp, loc_t, (ang - math.pi * 0.5, 0.0, 0.0))
        all_objs.append(rv_t)
    # Outward rim face bolts (visible on wheel face!)
    rmid = 0.5 * (r_wood_in + r_wood_out)
    for i in range(spoke_count):
        ang = (2.0 * math.pi * i) / spoke_count
        loc_f = (side_sign_x * hw, rmid * math.cos(ang), rmid * math.sin(ang))
        rot_y = math.pi * 0.5 if side_sign_x > 0 else -math.pi * 0.5
        rv_f = bpy.data.objects.new(f"{wheel_name}_Rim_Bolt_{i + 1:02d}", shared_rivet_mesh)
        collection.objects.link(rv_f)
        _parent_keep_local(rv_f, fast_grp, loc_f, (0.0, rot_y, 0.0))
        all_objs.append(rv_f)

    return root, all_objs


def _build_shared_wheel_part_meshes(
    prefix: str,
    *,
    radius: float,
    width: float,
    spoke_count: int,
    rim_t: float,
    tire_t: float,
    hub_r: float,
    hmats: dict[str, bpy.types.Material],
) -> dict[str, bpy.types.Mesh]:
    """Create reusable shared mesh datablocks for one complete hierarchical wheel assembly."""
    r_wood_out = max(0.10, radius - tire_t)
    r_wood_in = max(hub_r * 1.45, r_wood_out - rim_t)
    hw = width * 0.5
    segs = 64

    # 1. Chamfered wooden felloe rim (tangential wood-grain UVs!)
    bm_r = bmesh.new()
    uv_r = bm_r.loops.layers.uv.verify()
    cham = min(0.009, width * 0.14)
    prof_r = [
        (-hw, r_wood_in + cham), (-hw + cham, r_wood_in),
        (hw - cham, r_wood_in), (hw, r_wood_in + cham),
        (hw, r_wood_out - cham * 0.4), (-hw, r_wood_out - cham * 0.4),
    ]
    rings_r = [[bm_r.verts.new((px, pr * math.cos(2 * math.pi * i / segs), pr * math.sin(2 * math.pi * i / segs))) for px, pr in prof_r] for i in range(segs)]
    for i in range(segs):
        j = (i + 1) % segs
        u0, u1 = (i / segs) * 4.0, ((i + 1) / segs) * 4.0
        for p in range(len(prof_r)):
            q = (p + 1) % len(prof_r)
            f = bm_r.faces.new((rings_r[i][p], rings_r[j][p], rings_r[j][q], rings_r[i][q]))
            f.material_index = 0
            f.loops[0][uv_r].uv = (p / len(prof_r), u0)
            f.loops[1][uv_r].uv = (p / len(prof_r), u1)
            f.loops[2][uv_r].uv = ((p + 1) / len(prof_r), u1)
            f.loops[3][uv_r].uv = ((p + 1) / len(prof_r), u0)
    bmesh.ops.recalc_face_normals(bm_r, faces=list(bm_r.faces))
    me_rim = bpy.data.meshes.new(f"Mesh_{prefix}_Wooden_Rim")
    bm_r.to_mesh(me_rim); bm_r.free()
    me_rim.materials.append(hmats["wheel_wood"])
    for poly in me_rim.polygons:
        poly.use_smooth = True

    # 2. Beveled outer forged-iron tire
    bm_t = bmesh.new()
    uv_t = bm_t.loops.layers.uv.verify()
    thw = hw * 1.09
    tcham = min(0.005, tire_t * 0.35)
    prof_t = [
        (-thw, r_wood_out - 0.003), (thw, r_wood_out - 0.003),
        (thw, radius - tcham), (thw - tcham, radius),
        (-thw + tcham, radius), (-thw, radius - tcham),
    ]
    rings_t = [[bm_t.verts.new((px, pr * math.cos(2 * math.pi * i / segs), pr * math.sin(2 * math.pi * i / segs))) for px, pr in prof_t] for i in range(segs)]
    for i in range(segs):
        j = (i + 1) % segs
        u0, u1 = (i / segs) * 4.5, ((i + 1) / segs) * 4.5
        for p in range(len(prof_t)):
            q = (p + 1) % len(prof_t)
            f = bm_t.faces.new((rings_t[i][p], rings_t[j][p], rings_t[j][q], rings_t[i][q]))
            f.material_index = 0
            f.loops[0][uv_t].uv = (u0, p / len(prof_t))
            f.loops[1][uv_t].uv = (u1, p / len(prof_t))
            f.loops[2][uv_t].uv = (u1, (p + 1) / len(prof_t))
            f.loops[3][uv_t].uv = (u0, (p + 1) / len(prof_t))
    bmesh.ops.recalc_face_normals(bm_t, faces=list(bm_t.faces))
    me_tire = bpy.data.meshes.new(f"Mesh_{prefix}_Iron_Tire")
    bm_t.to_mesh(me_tire); bm_t.free()
    me_tire.materials.append(hmats["iron"])
    for poly in me_tire.polygons:
        poly.use_smooth = True

    # 3. Turned wooden hub barrel
    hub_len = width * 1.90
    hsegs = 32
    bm_hb = bmesh.new()
    uv_hb = bm_hb.loops.layers.uv.verify()
    prof_h = [
        (-hub_len * 0.50, hub_r * 0.72), (-hub_len * 0.44, hub_r * 0.88),
        (-hub_len * 0.24, hub_r * 1.07), (hub_len * 0.24, hub_r * 1.07),
        (hub_len * 0.44, hub_r * 0.88), (hub_len * 0.50, hub_r * 0.72),
    ]
    h_rings = [[bm_hb.verts.new((px, pr * math.cos(2 * math.pi * i / hsegs), pr * math.sin(2 * math.pi * i / hsegs))) for i in range(hsegs)] for px, pr in prof_h]
    for si in range(len(h_rings) - 1):
        for i in range(hsegs):
            j = (i + 1) % hsegs
            f = bm_hb.faces.new((h_rings[si][i], h_rings[si][j], h_rings[si + 1][j], h_rings[si + 1][i]))
            f.material_index = 0
            f.loops[0][uv_hb].uv = (si / 5.0, i / hsegs * 2.0)
            f.loops[1][uv_hb].uv = (si / 5.0, (i + 1) / hsegs * 2.0)
            f.loops[2][uv_hb].uv = ((si + 1) / 5.0, (i + 1) / hsegs * 2.0)
            f.loops[3][uv_hb].uv = ((si + 1) / 5.0, i / hsegs * 2.0)
    bm_hb.faces.new(list(reversed(h_rings[0]))).material_index = 0
    bm_hb.faces.new(list(h_rings[-1])).material_index = 0
    bmesh.ops.recalc_face_normals(bm_hb, faces=list(bm_hb.faces))
    me_hb = bpy.data.meshes.new(f"Mesh_{prefix}_Hub_Barrel")
    bm_hb.to_mesh(me_hb); bm_hb.free()
    me_hb.materials.append(hmats["wood_dark"])
    for poly in me_hb.polygons:
        poly.use_smooth = True

    # 4. Iron hub compression bands
    bm_bd = bmesh.new()
    for bx, br in ((-hub_len * 0.34, hub_r * 1.00), (hub_len * 0.34, hub_r * 1.00)):
        mo._add_bm_cyl(bm_bd, (bx, 0.0, 0.0), br, br, width * 0.24, segments=32, axis="X", mat_idx=0)
    fo._apply_planar_uv_bm(bm_bd, uv_scale=2.5)
    bmesh.ops.recalc_face_normals(bm_bd, faces=list(bm_bd.faces))
    me_bd = bpy.data.meshes.new(f"Mesh_{prefix}_Hub_Bands")
    bm_bd.to_mesh(me_bd); bm_bd.free()
    me_bd.materials.append(hmats["iron"])
    for poly in me_bd.polygons:
        poly.use_smooth = True

    # 5. Outward domed metal cap (+X facing) with flange ring
    bm_cap = bmesh.new()
    mo._add_bm_cyl(bm_cap, (0.010, 0.0, 0.0), hub_r * 0.72, hub_r * 0.64, 0.020, segments=28, axis="X", mat_idx=0)
    ret = bmesh.ops.create_icosphere(
        bm_cap, subdivisions=2, radius=hub_r * 0.56,
        matrix=Matrix.Translation((0.020, 0.0, 0.0)) @ Matrix.Diagonal((0.55, 1.0, 1.0, 1.0)),
    )
    mo._set_faces_mat(bm_cap, list({f for v in ret["verts"] for f in v.link_faces}), 0)
    fo._apply_planar_uv_bm(bm_cap, uv_scale=2.8)
    bmesh.ops.recalc_face_normals(bm_cap, faces=list(bm_cap.faces))
    me_cap = bpy.data.meshes.new(f"Mesh_{prefix}_Outer_Cap")
    bm_cap.to_mesh(me_cap); bm_cap.free()
    me_cap.materials.append(hmats["iron"])
    for poly in me_cap.polygons:
        poly.use_smooth = True

    # 6. Inward recessed axle socket collar (-X facing)
    bm_sk = bmesh.new()
    mo._add_bm_ring_x(bm_sk, hub_r * 0.42, hub_r * 0.68, 0.036, segments=28, mat_idx=0, x_offset=-0.014)
    fo._apply_planar_uv_bm(bm_sk, uv_scale=2.8)
    bmesh.ops.recalc_face_normals(bm_sk, faces=list(bm_sk.faces))
    me_sk = bpy.data.meshes.new(f"Mesh_{prefix}_Axle_Socket")
    bm_sk.to_mesh(me_sk); bm_sk.free()
    me_sk.materials.append(hmats["iron"])
    for poly in me_sk.polygons:
        poly.use_smooth = True

    # 7. Shared spoke + rivet definitions
    spoke_len = (r_wood_in + 0.012) - (hub_r * 0.88)
    me_sp = _build_reusable_spoke_mesh(
        f"Mesh_{prefix}_Spoke_Shared",
        spoke_len=spoke_len,
        spoke_w_hub=max(0.024, radius * 0.072),
        spoke_t_hub=max(0.020, width * 0.52),
        wood_mat=hmats["wheel_wood"],
        iron_mat=hmats["iron"],
    )
    me_rv = _build_reusable_rivet_mesh(
        f"Mesh_{prefix}_Rivet_Shared",
        radius=max(0.008, tire_t * 0.52),
        iron_mat=hmats["iron"],
    )
    return {
        "rim": me_rim, "tire": me_tire, "hub_barrel": me_hb, "hub_bands": me_bd,
        "outer_cap": me_cap, "axle_socket": me_sk, "spoke": me_sp, "rivet": me_rv,
    }


# ---------------------------------------------------------------------------
# 1. Autonomous Component-First Wheeled Vehicle Builder
# ---------------------------------------------------------------------------


def reconstruct_component_first_wheeled(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Cart",
    candidates: list[dict[str, Any]] | None = None,
    texture_library_dir: str = "",
    detail_level: str = "detailed",
    empty_parent_glb_path: str = "",
) -> dict[str, Any]:
    """Construct clean empty wheelless cargo body + true hierarchical wheel assemblies."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    cands = candidates or []
    wl = mo._cand_by_key(cands, "wheel_left") or {}
    wp = wl.get("extra_params") or {}
    body_c = mo._cand_by_key(cands, "cargo_body") or {}
    bp = body_c.get("extra_params") or {}

    radius = float(wp.get("radius", 0.40))
    width = float(wp.get("width", 0.09))
    spoke_count = max(4, min(16, int(wp.get("spoke_count", 8))))
    rim_t = max(0.048, float(wp.get("rim_thickness", radius * 0.15)))
    tire_t = max(0.013, float(wp.get("iron_tire_thickness", radius * 0.042)))
    hub_r = max(0.072, float(wp.get("hub_radius", radius * 0.22)))
    det_wheel_cx = float(wp.get("center_x", 0.64))
    axle_y = float(wp.get("axle_y", 0.37))
    det_cut_x = float(bp.get("body_cut_x", 0.55))

    col = mo._make_collection(f"Forge3D_CF_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = fo._make_harmonized_mats(tlib, f"Mat_{asset_name}")

    master, (bmin, bmax) = fo._import_source_glb_preserving_materials(source_glb_path)
    orig_tris = fo._count_tris(master)

    z_floor = float(bmin.z)
    axle_z = z_floor + radius
    total_h = max(bmax.z - bmin.z, 1e-4)

    # Measure TRUE outer cargo wall plane strictly ABOVE wheel tops (strips 100% of circular wheel rims!)
    z_wall_lo = max(axle_z + radius * 1.12, bmax.z - 0.22 * total_h)
    wall_xs = [
        abs(v.co.x)
        for v in master.data.vertices
        if z_wall_lo <= v.co.z <= bmax.z and abs(v.co.y - axle_y) < radius * 1.35
    ]
    if len(wall_xs) >= 60:
        wall_xs.sort()
        upper_body_hw = float(wall_xs[int(len(wall_xs) * 0.94)])
        body_cut_x = max(0.32, upper_body_hw - 0.002)
    else:
        body_cut_x = max(0.32, det_cut_x)

    # Cleanly remove 100% of wheel + hub volume outboard of body_cut_x (keeps upper wall & handles intact!)
    wheel_r_excl = radius * 1.20
    bisect_planes = [
        (Vector((body_cut_x, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
        (Vector((-body_cut_x, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
    ]

    def _keep_clean_body(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()
        if abs(c.x) <= body_cut_x + 1e-4:
            return True
        dy = c.y - axle_y
        dz = c.z - axle_z
        if math.hypot(dy, dz) <= wheel_r_excl:
            return False
        if c.z < axle_z + radius * 1.08 and abs(dy) <= radius * 1.22:
            return False
        return True

    obj_body, body_tris = fo._extract_zone_object(
        master,
        f"{asset_name}_CargoBody",
        _keep_clean_body,
        bisect_planes=bisect_planes,
        cap_mat=hmats["wood"],
        keep_largest_only=True,
        min_island_faces=24,
        collection=col,
    )
    bpy.data.objects.remove(master, do_unlink=True)

    # Measure ACTUAL wall plane post-cut
    body_pts_wz = [
        abs(v.co.x)
        for v in obj_body.data.vertices
        if math.hypot(v.co.y - axle_y, v.co.z - axle_z) <= radius * 1.05
    ]
    actual_body_hw = max(body_pts_wz) if body_pts_wz else body_cut_x

    # Add flush clean harmonized undercarriage bolster + axle mounting brackets
    bm_bol = bmesh.new()
    axle_r = max(0.030, hub_r * 0.44)
    mo._add_bm_box(bm_bol, (0.0, axle_y, axle_z + axle_r * 0.45), (actual_body_hw * 1.88, axle_r * 2.8, axle_r * 2.2), mat_idx=0, bevel=0.008)
    for sx in (-1.0, 1.0):
        mo._add_bm_box(bm_bol, (sx * actual_body_hw * 0.72, axle_y, axle_z), (0.068, axle_r * 2.6, axle_r * 2.5), mat_idx=1, bevel=0.004)
    fo._apply_planar_uv_bm(bm_bol, uv_scale=1.5)
    obj_bol = _build_single_mesh_obj(f"{asset_name}_Axle_Mounts", bm_bol, [hmats["wood_dark"], hmats["iron"]], col, smooth=False)
    _parent_keep_local(obj_bol, obj_body)

    # Optional empty wheelless parent GLB export for independent validation!
    if empty_parent_glb_path:
        ep = Path(empty_parent_glb_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        geometry_ops.deselect_all()
        obj_body.select_set(True)
        obj_bol.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(ep), export_format="GLB", use_selection=True,
            export_yup=True, export_texcoords=True, export_normals=True,
            export_tangents=True, export_materials="EXPORT", export_extras=True,
        )

    # Build shared reusable hierarchical wheel part meshes ONCE (instanced onto Left & Right!)
    parts = _build_shared_wheel_part_meshes(
        asset_name, radius=radius, width=width, spoke_count=spoke_count,
        rim_t=rim_t, tire_t=tire_t, hub_r=hub_r, hmats=hmats,
    )
    hub_half_len = width * 0.95 + 0.036
    wheel_cx = max(det_wheel_cx, actual_body_hw + hub_half_len + 0.028)

    # Main Axle spanning cleanly between wheel sockets
    bm_ax = bmesh.new()
    axle_span = (wheel_cx + width * 0.92) * 2.0
    mo._add_bm_cyl(bm_ax, (0.0, 0.0, 0.0), axle_r, axle_r, axle_span, segments=28, axis="X", mat_idx=0)
    for sx in (-1.0, 1.0):
        mo._add_bm_cyl(bm_ax, (sx * (wheel_cx - hub_half_len - 0.008), 0.0, 0.0), axle_r * 1.24, axle_r * 1.24, 0.026, segments=24, axis="X", mat_idx=1)
    fo._apply_planar_uv_bm(bm_ax, uv_scale=1.6)
    obj_axle = _build_single_mesh_obj(f"{asset_name}_Axle", bm_ax, [hmats["wood_dark"], hmats["iron"]], col, smooth=True)
    _parent_keep_local(obj_axle, obj_body, (0.0, axle_y, axle_z))

    # Build Left & Right Wheel subtrees (outward cap & inward socket guaranteed on BOTH sides!)
    w_l_root, w_l_objs = _build_hierarchical_wheel_subtree(
        f"{asset_name}_Wheel_Left", side_sign_x=1.0,
        radius=radius, width=width, spoke_count=spoke_count,
        rim_t=rim_t, tire_t=tire_t, hub_r=hub_r, hmats=hmats,
        shared_spoke_mesh=parts["spoke"], shared_rivet_mesh=parts["rivet"],
        shared_rim_mesh=parts["rim"], shared_tire_mesh=parts["tire"],
        shared_hub_barrel_mesh=parts["hub_barrel"], shared_hub_bands_mesh=parts["hub_bands"],
        shared_outer_cap_mesh=parts["outer_cap"], shared_axle_socket_mesh=parts["axle_socket"],
        collection=col, parent=obj_body, location=(wheel_cx, axle_y, axle_z),
    )
    w_r_root, w_r_objs = _build_hierarchical_wheel_subtree(
        f"{asset_name}_Wheel_Right", side_sign_x=-1.0,
        radius=radius, width=width, spoke_count=spoke_count,
        rim_t=rim_t, tire_t=tire_t, hub_r=hub_r, hmats=hmats,
        shared_spoke_mesh=parts["spoke"], shared_rivet_mesh=parts["rivet"],
        shared_rim_mesh=parts["rim"], shared_tire_mesh=parts["tire"],
        shared_hub_barrel_mesh=parts["hub_barrel"], shared_hub_bands_mesh=parts["hub_bands"],
        shared_outer_cap_mesh=parts["outer_cap"], shared_axle_socket_mesh=parts["axle_socket"],
        collection=col, parent=obj_body, location=(-wheel_cx, axle_y, axle_z),
    )

    s_l = mo._make_socket("wheel_left", (wheel_cx, axle_y, axle_z), parent=obj_body, collection=col, extras={"relationship": "rotational_axle", "axis": [1, 0, 0], "wheel_radius": round(radius, 5), "physics_detachable": True})
    s_r = mo._make_socket("wheel_right", (-wheel_cx, axle_y, axle_z), parent=obj_body, collection=col, extras={"relationship": "rotational_axle", "axis": [1, 0, 0], "wheel_radius": round(radius, 5), "physics_detachable": True})
    s_l.matrix_parent_inverse = Matrix.Identity(4); s_l.location = Vector((wheel_cx, axle_y, axle_z))
    s_r.matrix_parent_inverse = Matrix.Identity(4); s_r.location = Vector((-wheel_cx, axle_y, axle_z))

    bpy.context.view_layer.update()
    export_objs = [obj_body, obj_bol, obj_axle] + w_l_objs + w_r_objs + [s_l, s_r]
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=export_objs)

    # Calculate honest unique vs rendered triangle totals!
    seen_meshes: set[str] = set()
    unique_tris = 0
    rendered_tris = 0
    for o in export_objs:
        if o.type != "MESH":
            continue
        t_o = fo._count_tris(o)
        rendered_tris += t_o
        if o.data.name not in seen_meshes:
            seen_meshes.add(o.data.name)
            unique_tris += t_o

    return {
        **exp,
        "reconstruction_profile": "autonomous_component_first",
        "detail_level": detail_level,
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(body_tris),
        "geometry_retention_pct": round(100.0 * body_tris / max(orig_tris, 1), 1),
        "unique_triangles": int(unique_tris),
        "rendered_triangles": int(rendered_tris),
        "wheel_radius": round(radius, 5),
        "wheel_center_x": round(wheel_cx, 5),
        "axle_y": round(axle_y, 5),
        "axle_z": round(axle_z, 5),
        "actual_body_cut_x": round(actual_body_hw, 5),
        "wheel_body_clearance": round(wheel_cx - hub_half_len - actual_body_hw, 5),
        "spoke_count": spoke_count,
        "rivets_per_wheel": spoke_count * 3,
        "instanced_spokes": True,
        "instanced_rivets": True,
        "empty_parent_glb_path": str(empty_parent_glb_path) if empty_parent_glb_path else "",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Autonomous Component-First Multi-Deck Workbench Builder
# ---------------------------------------------------------------------------


def _build_hierarchical_bottle(
    name: str,
    location: tuple[float, float, float],
    height: float,
    radius: float,
    liquid_rgb: tuple[float, float, float],
    shape: str,
    cork_mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    grp = _make_empty_group(name, location, parent=parent, collection=col)
    mat_glass = mo._make_pbr_mat(
        f"Mat_Glass_{name}",
        (min(1.0, liquid_rgb[0] * 0.25 + 0.72), min(1.0, liquid_rgb[1] * 0.25 + 0.72), min(1.0, liquid_rgb[2] * 0.25 + 0.72)),
        roughness=0.04, metallic=0.0, transmission=0.88, alpha=0.16, ior=1.50, coat=0.88, specular=0.95,
    )
    mat_liq = mo._make_pbr_mat(
        f"Mat_Liquid_{name}",
        liquid_rgb, roughness=0.08, metallic=0.0, transmission=0.12, alpha=0.96, ior=1.36,
        emission_rgb=liquid_rgb, emission_strength=0.45,
    )
    if shape == "tall_bottle":
        g_prof = [(radius * 0.56, 0.0), (radius * 0.78, height * 0.08), (radius * 0.80, height * 0.54), (radius * 0.34, height * 0.70), (radius * 0.32, height * 0.89), (radius * 0.42, height * 0.93)]
        l_prof = [(radius * 0.50, 0.012), (radius * 0.69, height * 0.09), (radius * 0.70, height * 0.48)]
    elif shape == "squat_jar":
        g_prof = [(radius * 0.68, 0.0), (radius * 1.02, height * 0.20), (radius * 0.98, height * 0.58), (radius * 0.54, height * 0.76), (radius * 0.50, height * 0.89), (radius * 0.60, height * 0.93)]
        l_prof = [(radius * 0.60, 0.012), (radius * 0.90, height * 0.20), (radius * 0.86, height * 0.48)]
    else:
        g_prof = [(radius * 0.52, 0.0), (radius * 0.98, height * 0.22), (radius * 1.00, height * 0.42), (radius * 0.62, height * 0.64), (radius * 0.30, height * 0.74), (radius * 0.30, height * 0.89), (radius * 0.40, height * 0.93)]
        l_prof = [(radius * 0.45, 0.012), (radius * 0.86, height * 0.22), (radius * 0.87, height * 0.42), (radius * 0.64, height * 0.52)]

    bm_g = bmesh.new(); mo._add_bm_lathe_z(bm_g, g_prof, segments=32, mat_idx=0, cap_bottom=True, cap_top=False); fo._apply_planar_uv_bm(bm_g, 2.0)
    o_g = _build_single_mesh_obj(f"{name}_Glass", bm_g, [mat_glass], col, smooth=True); _parent_keep_local(o_g, grp)

    bm_l = bmesh.new(); mo._add_bm_lathe_z(bm_l, l_prof, segments=28, mat_idx=0, cap_bottom=True, cap_top=True); fo._apply_planar_uv_bm(bm_l, 2.0)
    o_l = _build_single_mesh_obj(f"{name}_Liquid", bm_l, [mat_liq], col, smooth=True); _parent_keep_local(o_l, grp)

    bm_c = bmesh.new(); mo._add_bm_cyl(bm_c, (0.0, 0.0, height * 0.93), radius * 0.27, radius * 0.34, height * 0.14, segments=20, mat_idx=0); fo._apply_planar_uv_bm(bm_c, 2.0)
    o_c = _build_single_mesh_obj(f"{name}_Cork", bm_c, [cork_mat], col, smooth=True); _parent_keep_local(o_c, grp)

    return [grp, o_g, o_l, o_c]


def reconstruct_component_first_workbench(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Workbench",
    candidates: list[dict[str, Any]] | None = None,
    texture_library_dir: str = "",
    detail_level: str = "detailed",
    empty_parent_glb_path: str = "",
) -> dict[str, Any]:
    """Clean empty workbench decks (zero duplicate ghosts!) + real hollow drawers + independent props."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    cands = candidates or []
    frame_c = mo._cand_by_key(cands, "workbench_frame") or {}
    fp = frame_c.get("extra_params") or {}

    col = mo._make_collection(f"Forge3D_CF_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = fo._make_harmonized_mats(tlib, f"Mat_{asset_name}")
    mat_cork = mo._make_pbr_mat(f"Mat_{asset_name}_Cork", (0.58, 0.42, 0.24), roughness=0.92, specular=0.18)
    mat_wax = mo._make_pbr_mat(f"Mat_{asset_name}_Wax", (0.94, 0.89, 0.76), roughness=0.42, specular=0.45)
    mat_flame = mo._make_pbr_mat(f"Mat_{asset_name}_Flame", (1.0, 0.68, 0.20), roughness=0.15, emission_rgb=(1.0, 0.62, 0.14), emission_strength=6.5)

    master, (bmin, bmax) = fo._import_source_glb_preserving_materials(source_glb_path)
    orig_tris = fo._count_tris(master)
    w = float(bmax.x - bmin.x)
    d = float(bmax.y - bmin.y)
    h = float(bmax.z - bmin.z)
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)
    main_z = float(fp.get("main_deck_z", bmin.z + 0.52 * h))
    upper_z = float(fp.get("upper_deck_z", bmin.z + 0.80 * h))
    lower_z = float(fp.get("lower_deck_z", bmin.z + 0.16 * h))

    apron_h = h * 0.115
    pocket_z_top = main_z - 0.055
    pocket_z_bot = pocket_z_top - apron_h
    pocket_z_mid = 0.5 * (pocket_z_top + pocket_z_bot)
    drw_w = w * 0.34
    drw_h = apron_h * 0.90
    drw_d = d * 0.58
    y_front = bmin.y + 0.042

    # Clean EMPTY structure: strictly remove ALL non-structural prop geometry above EVERY deck!
    # Preserves legs, corner posts, hutch side uprights (outer 12% X), and back board (rear 18% Y).
    def _is_structural_keep(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()
        # Exclude drawer pocket cavity completely so hollow drawers slide cleanly with visible interiors!
        if (bmin.y - 0.08 <= c.y <= y_front + 0.085) and (pocket_z_bot <= c.z <= pocket_z_top) and (cx - drw_w - 0.04 <= c.x <= cx + drw_w + 0.04):
            return False
        is_side_upright = (c.x < bmin.x + 0.115 * w) or (c.x > bmax.x - 0.115 * w)
        is_back_rail = c.y > bmax.y - 0.19 * d
        # Clear main tabletop deck completely incl. rear edge (zero bottle/book/mortar/candle ghosts!)
        if (main_z + 0.010 <= c.z <= upper_z - 0.048) and not is_side_upright:
            return False
        # Clear upper shelf deck completely incl. rear edge (zero bottle ghosts!)
        if (c.z >= upper_z + 0.010) and not is_side_upright:
            return False
        # Clear lower shelf deck completely (zero chest/book ghosts!)
        if (lower_z + 0.012 <= c.z <= pocket_z_bot - 0.015) and (c.x > bmin.x + 0.16 * w) and (c.x < bmax.x - 0.16 * w) and not is_back_rail:
            return False
        return True

    obj_struct, struct_tris = fo._extract_zone_object(
        master, f"{asset_name}_Structure", _is_structural_keep,
        bisect_planes=[
            (Vector((0.0, 0.0, main_z + 0.010)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 0.0, upper_z + 0.010)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 0.0, lower_z + 0.012)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, y_front + 0.085, 0.0)), Vector((0.0, 1.0, 0.0))),
        ],
        cap_mat=hmats["wood"], keep_largest_only=True, min_island_faces=24, collection=col,
    )
    bpy.data.objects.remove(master, do_unlink=True)

    # Reconstruct clean finished harmonized oak deck planks + drawer bay dark cavity liner!
    bm_decks = bmesh.new()
    mo._add_bm_box(bm_decks, (cx, cy - 0.015, main_z + 0.002), (w * 0.96, d * 0.88, 0.018), mat_idx=0, bevel=0.004)
    mo._add_bm_box(bm_decks, (cx, cy + d * 0.22, upper_z + 0.002), (w * 0.84, d * 0.36, 0.016), mat_idx=0, bevel=0.003)
    mo._add_bm_box(bm_decks, (cx, cy, lower_z + 0.002), (w * 0.78, d * 0.74, 0.016), mat_idx=0, bevel=0.003)
    # Recessed dark drawer bay backer (prevents seeing empty void when drawers open)
    mo._add_bm_box(bm_decks, (cx, y_front + drw_d * 0.56, pocket_z_mid), (drw_w * 2.16, drw_d * 0.96, pocket_z_top - pocket_z_bot - 0.004), mat_idx=1, bevel=0.002)
    fo._apply_planar_uv_bm(bm_decks, uv_scale=1.25)
    obj_decks = _build_single_mesh_obj(f"{asset_name}_Finished_Decks", bm_decks, [hmats["wood"], hmats["wood_dark"]], col, smooth=False)
    _parent_keep_local(obj_decks, obj_struct)

    if empty_parent_glb_path:
        ep = Path(empty_parent_glb_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        geometry_ops.deselect_all()
        obj_struct.select_set(True)
        obj_decks.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(ep), export_format="GLB", use_selection=True,
            export_yup=True, export_texcoords=True, export_normals=True,
            export_tangents=True, export_materials="EXPORT", export_extras=True,
        )

    export_objs: list[bpy.types.Object] = [obj_struct, obj_decks]

    # Build hierarchical hollow drawers with PROUD antique-brass handles!
    for dname, x0, x1 in (("Drawer_Left", cx - drw_w - 0.03, cx - 0.03), ("Drawer_Right", cx + 0.03, cx + drw_w + 0.03)):
        mid_x = 0.5 * (x0 + x1)
        bx_w = (x1 - x0) - 0.010
        wt = 0.020
        d_grp = _make_empty_group(f"{asset_name}_{dname}", (mid_x, y_front - 0.006, pocket_z_mid), parent=obj_struct, collection=col)
        export_objs.append(d_grp)

        bm_box = bmesh.new()
        mo._add_bm_box(bm_box, (0.0, drw_d * 0.50, -drw_h * 0.5 + wt * 0.5), (bx_w, drw_d, wt), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_box, (-bx_w * 0.5 + wt * 0.5, drw_d * 0.50, 0.0), (wt, drw_d, drw_h), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_box, (bx_w * 0.5 - wt * 0.5, drw_d * 0.50, 0.0), (wt, drw_d, drw_h), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_box, (0.0, drw_d - wt * 0.5, 0.0), (bx_w, wt, drw_h), mat_idx=0, bevel=0.002)
        fo._apply_planar_uv_bm(bm_box, uv_scale=1.6)
        o_box = _build_single_mesh_obj(f"{asset_name}_{dname}_Box", bm_box, [hmats["wood_dark"]], col, smooth=False)
        _parent_keep_local(o_box, d_grp); export_objs.append(o_box)

        bm_fr = bmesh.new()
        mo._add_bm_box(bm_fr, (0.0, 0.014, 0.0), (bx_w + 0.016, 0.036, drw_h + 0.012), mat_idx=0, bevel=0.005)
        mo._add_bm_box(bm_fr, (0.0, -0.006, 0.0), (bx_w * 0.84, 0.012, drw_h * 0.72), mat_idx=0, bevel=0.003)
        for sx in (-1.0, 1.0):
            mo._add_bm_box(bm_fr, (sx * (bx_w * 0.5 - 0.008), -0.006, 0.0), (0.030, 0.016, drw_h + 0.008), mat_idx=1, bevel=0.002)
        fo._apply_planar_uv_bm(bm_fr, uv_scale=1.6)
        o_fr = _build_single_mesh_obj(f"{asset_name}_{dname}_Front", bm_fr, [hmats["wood"], hmats["iron"]], col, smooth=False)
        _parent_keep_local(o_fr, d_grp); export_objs.append(o_fr)

        # Clearly visible proud antique-brass bail pull handle
        bm_hd = bmesh.new()
        mo._add_bm_box(bm_hd, (0.0, -0.018, 0.0), (bx_w * 0.28, 0.010, drw_h * 0.40), mat_idx=0, bevel=0.003)
        mo._add_bm_box(bm_hd, (0.0, -0.048, -0.006), (bx_w * 0.22, 0.016, 0.018), mat_idx=0, bevel=0.004)
        for sx in (-1.0, 1.0):
            mo._add_bm_box(bm_hd, (sx * bx_w * 0.10, -0.034, 0.0), (0.014, 0.030, 0.018), mat_idx=0, bevel=0.002)
        fo._apply_planar_uv_bm(bm_hd, uv_scale=2.5)
        o_hd = _build_single_mesh_obj(f"{asset_name}_{dname}_Handle", bm_hd, [hmats["brass"]], col, smooth=True)
        _parent_keep_local(o_hd, d_grp); export_objs.append(o_hd)

        s_d = mo._make_socket(dname.lower(), d_grp.location, parent=obj_struct, collection=col, extras={"relationship": "linear_slide", "axis": [0, -1, 0], "max_limit": round(drw_d * 0.68, 4)})
        s_d.matrix_parent_inverse = Matrix.Identity(4); s_d.location = Vector(d_grp.location)
        export_objs.append(s_d)

    # Independently constructed props placed cleanly atop finished decks (zero duplicates!)
    # Use measured candidate pivots when present; fallback sensibly inside deck margins
    pot_defaults = [
        ("potion_green", f"{asset_name}_Potion_Green", (-w * 0.21, cy + 0.02, main_z + 0.011), h * 0.145, 0.068, (0.06, 0.84, 0.20), "round_flask"),
        ("potion_blue", f"{asset_name}_Potion_Blue", (-w * 0.24, cy + d * 0.20, upper_z + 0.010), h * 0.145, 0.056, (0.08, 0.36, 0.96), "tall_bottle"),
        ("potion_red", f"{asset_name}_Potion_Red", (-w * 0.13, cy + d * 0.20, upper_z + 0.010), h * 0.125, 0.058, (0.94, 0.10, 0.12), "round_flask"),
        ("potion_purple", f"{asset_name}_Potion_Purple", (-w * 0.03, cy + d * 0.20, upper_z + 0.010), h * 0.102, 0.052, (0.64, 0.14, 0.92), "squat_jar"),
    ]
    for pkey, pname, def_loc, ph, pr, lrgb, psh in pot_defaults:
        cc = mo._cand_by_key(cands, pkey)
        loc = def_loc
        if cc and cc.get("pivot_blender"):
            px, py, _pz = cc["pivot_blender"]
            loc = (float(px), float(py), def_loc[2])
        export_objs.extend(_build_hierarchical_bottle(pname, loc, ph, pr, lrgb, psh, mat_cork, obj_struct, col))

    def _measured_xy(cand_key: str, default_xy: tuple[float, float], margin_x: float = 0.09, margin_y: float = 0.08) -> tuple[float, float]:
        cc = mo._cand_by_key(cands, cand_key)
        if cc and cc.get("pivot_blender"):
            px, py = float(cc["pivot_blender"][0]), float(cc["pivot_blender"][1])
            px = max(bmin.x + margin_x * w, min(bmax.x - margin_x * w, px))
            py = max(bmin.y + margin_y * d, min(bmax.y - margin_y * d, py))
            return px, py
        return default_xy

    # Mortar & separate Pestle
    mx_p, my_p = _measured_xy("mortar_and_pestle", (-w * 0.34, cy - 0.08), 0.10, 0.12)
    m_grp = _make_empty_group(f"{asset_name}_Mortar_Assembly", (mx_p, my_p, main_z + 0.011), parent=obj_struct, collection=col)
    export_objs.append(m_grp)
    bm_m = bmesh.new()
    mo._add_bm_lathe_z(bm_m, [(0.068, 0.0), (0.095, 0.048), (0.106, 0.115), (0.094, 0.125), (0.078, 0.115), (0.062, 0.036)], segments=32, mat_idx=0, cap_bottom=True, cap_top=False)
    fo._apply_planar_uv_bm(bm_m, 2.2)
    o_mb = _build_single_mesh_obj(f"{asset_name}_Stone_Mortar", bm_m, [hmats["stone"]], col, smooth=True)
    _parent_keep_local(o_mb, m_grp); export_objs.append(o_mb)
    bm_pe = bmesh.new()
    mo._add_bm_cyl(bm_pe, (0.0, 0.0, 0.095), 0.018, 0.011, 0.185, segments=18, mat_idx=0)
    fo._apply_planar_uv_bm(bm_pe, 2.2)
    o_pe = _build_single_mesh_obj(f"{asset_name}_Stone_Pestle", bm_pe, [hmats["stone"]], col, smooth=True)
    _parent_keep_local(o_pe, m_grp, (0.032, -0.014, 0.030), (0.36, 0.42, 0.0)); export_objs.append(o_pe)

    # Clean Open Spellbook (leather cover + cream parchment page block, zero brown remnants!)
    bx_p, by_p = _measured_xy("open_spellbook", (cx + 0.02, cy - 0.06), 0.18, 0.16)
    bk_grp = _make_empty_group(f"{asset_name}_Open_Spellbook", (bx_p, by_p, main_z + 0.011), parent=obj_struct, collection=col)
    export_objs.append(bk_grp)
    bm_cov = bmesh.new()
    mo._add_bm_box(bm_cov, (0.0, 0.0, 0.008), (0.44, 0.30, 0.016), mat_idx=0, bevel=0.003)
    fo._apply_planar_uv_bm(bm_cov, 2.0)
    o_cov = _build_single_mesh_obj(f"{asset_name}_Book_Covers", bm_cov, [hmats["leather"]], col, smooth=False)
    _parent_keep_local(o_cov, bk_grp); export_objs.append(o_cov)
    bm_pg = bmesh.new()
    for sx in (-1.0, 1.0):
        mo._add_bm_box(bm_pg, (sx * 0.102, 0.0, 0.030), (0.194, 0.272, 0.028), mat_idx=0, bevel=0.006, rot_euler=(0.0, -sx * 0.07, 0.0))
    fo._apply_planar_uv_bm(bm_pg, 2.2)
    o_pg = _build_single_mesh_obj(f"{asset_name}_Book_Pages", bm_pg, [hmats["parchment"]], col, smooth=True)
    _parent_keep_local(o_pg, bk_grp); export_objs.append(o_pg)

    # Intact Candlestick (Brass Holder + Wax Candle + Emissive Flame!)
    cx_p, cy_p = _measured_xy("candleholder", (w * 0.27, cy + 0.02), 0.10, 0.12)
    cd_grp = _make_empty_group(f"{asset_name}_Candlestick", (cx_p, cy_p, main_z + 0.011), parent=obj_struct, collection=col)
    export_objs.append(cd_grp)
    bm_ch = bmesh.new()
    mo._add_bm_lathe_z(bm_ch, [(0.068, 0.0), (0.072, 0.018), (0.024, 0.028), (0.018, 0.11), (0.034, 0.125), (0.028, 0.145)], segments=24, mat_idx=0, cap_bottom=True)
    fo._apply_planar_uv_bm(bm_ch, 2.5)
    o_ch = _build_single_mesh_obj(f"{asset_name}_Brass_Holder", bm_ch, [hmats["brass"]], col, smooth=True)
    _parent_keep_local(o_ch, cd_grp); export_objs.append(o_ch)
    bm_wx = bmesh.new()
    mo._add_bm_cyl(bm_wx, (0.0, 0.0, 0.185), 0.020, 0.019, 0.11, segments=20, mat_idx=0)
    fo._apply_planar_uv_bm(bm_wx, 2.5)
    o_wx = _build_single_mesh_obj(f"{asset_name}_Wax_Candle", bm_wx, [mat_wax], col, smooth=True)
    _parent_keep_local(o_wx, cd_grp); export_objs.append(o_wx)
    bm_fl = bmesh.new()
    bmesh.ops.create_icosphere(bm_fl, subdivisions=2, radius=0.018, matrix=Matrix.Translation((0.0, 0.0, 0.262)) @ Matrix.Diagonal((0.7, 0.7, 1.55, 1.0)))
    fo._apply_planar_uv_bm(bm_fl, 4.0)
    o_fl = _build_single_mesh_obj(f"{asset_name}_Candle_Flame", bm_fl, [mat_flame], col, smooth=True)
    _parent_keep_local(o_fl, cd_grp); export_objs.append(o_fl)

    # Rolled Scroll
    sx_p, sy_p = _measured_xy("rolled_scroll", (w * 0.33, cy - d * 0.22), 0.12, 0.10)
    bm_sc = bmesh.new()
    mo._add_bm_cyl(bm_sc, (0.0, 0.0, 0.026), 0.026, 0.026, 0.30, segments=20, axis="X", mat_idx=0)
    fo._apply_planar_uv_bm(bm_sc, 2.0)
    o_sc = _build_single_mesh_obj(f"{asset_name}_Rolled_Scroll", bm_sc, [hmats["parchment"]], col, smooth=True)
    _parent_keep_local(o_sc, obj_struct, (sx_p, sy_p, main_z + 0.011), (0.0, 0.0, 0.18)); export_objs.append(o_sc)

    # Lower Storage Chest & Book Stack
    lcx_p, lcy_p = _measured_xy("lower_chest", (-w * 0.20, cy - 0.02), 0.18, 0.18)
    bm_ch2 = bmesh.new()
    mo._add_bm_box(bm_ch2, (0.0, 0.0, 0.085), (0.36, 0.24, 0.17), mat_idx=0, bevel=0.008)
    for sx in (-0.12, 0.12):
        mo._add_bm_box(bm_ch2, (sx, 0.0, 0.085), (0.026, 0.248, 0.178), mat_idx=1, bevel=0.002)
    fo._apply_planar_uv_bm(bm_ch2, 1.8)
    o_ch2 = _build_single_mesh_obj(f"{asset_name}_Lower_Chest", bm_ch2, [hmats["wood_dark"], hmats["iron"]], col, smooth=False)
    _parent_keep_local(o_ch2, obj_struct, (lcx_p, lcy_p, lower_z + 0.010)); export_objs.append(o_ch2)

    lbx_p, lby_p = _measured_xy("lower_books", (w * 0.20, cy - 0.02), 0.18, 0.18)
    bm_bs = bmesh.new()
    mo._add_bm_box(bm_bs, (0.0, 0.0, 0.028), (0.28, 0.22, 0.056), mat_idx=0, bevel=0.004)
    mo._add_bm_box(bm_bs, (0.01, -0.01, 0.078), (0.25, 0.19, 0.044), mat_idx=1, bevel=0.004, rot_euler=(0.0, 0.0, 0.12))
    fo._apply_planar_uv_bm(bm_bs, 2.0)
    o_bs = _build_single_mesh_obj(f"{asset_name}_Lower_Books", bm_bs, [hmats["leather"], hmats["wood_dark"]], col, smooth=False)
    _parent_keep_local(o_bs, obj_struct, (lbx_p, lby_p, lower_z + 0.010)); export_objs.append(o_bs)

    bpy.context.view_layer.update()
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=export_objs)
    return {
        **exp,
        "reconstruction_profile": "autonomous_component_first",
        "detail_level": detail_level,
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(struct_tris),
        "geometry_retention_pct": round(100.0 * struct_tris / max(orig_tris, 1), 1),
        "main_deck_z": round(main_z, 5),
        "upper_deck_z": round(upper_z, 5),
        "lower_deck_z": round(lower_z, 5),
        "drawer_max_slide": round(drw_d * 0.68, 4),
        "empty_parent_glb_path": str(empty_parent_glb_path) if empty_parent_glb_path else "",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. General Multi-Component & Manipulation Ops
# ---------------------------------------------------------------------------


def reconstruct_component_first_assembly(
    archetype: str,
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch component-first reconstruction for ANY supported archetype."""
    if archetype == "wheeled_vehicle":
        return reconstruct_component_first_wheeled(
            source_glb_path, output_glb_path, output_blend_path,
            asset_name=kwargs.get("asset_name", "Cart"),
            candidates=kwargs.get("candidates"),
            texture_library_dir=kwargs.get("texture_library_dir", ""),
            detail_level=kwargs.get("detail_level", "detailed"),
            empty_parent_glb_path=kwargs.get("empty_parent_glb_path", ""),
        )
    if archetype == "multi_deck_workbench":
        return reconstruct_component_first_workbench(
            source_glb_path, output_glb_path, output_blend_path,
            asset_name=kwargs.get("asset_name", "Workbench"),
            candidates=kwargs.get("candidates"),
            texture_library_dir=kwargs.get("texture_library_dir", ""),
            detail_level=kwargs.get("detail_level", "detailed"),
            empty_parent_glb_path=kwargs.get("empty_parent_glb_path", ""),
        )
    if archetype == "elongated_weapon":
        return fo.reconstruct_weapon_assembly_fidelity(
            source_glb_path, output_glb_path, output_blend_path,
            asset_name=kwargs.get("asset_name", "Weapon"),
            candidates=kwargs.get("candidates"),
            texture_library_dir=kwargs.get("texture_library_dir", ""),
            gem_variant=kwargs.get("gem_variant", "emerald"),
        )
    return mo.reconstruct_stacked_prop_assembly(
        source_glb_path, output_glb_path, output_blend_path,
        asset_name=kwargs.get("asset_name", "Asset"),
        candidates=kwargs.get("candidates"),
        triangle_budgets=kwargs.get("triangle_budgets"),
    )


def _collect_subtree(root_obj: bpy.types.Object) -> list[bpy.types.Object]:
    out = [root_obj]
    stack = [root_obj]
    while stack:
        cur = stack.pop()
        for ch in cur.children:
            out.append(ch)
            stack.append(ch)
    return out


def extract_single_component_glb(
    assembly_path: str,
    node_name_query: str,
    output_glb_path: str,
    *,
    include_children: bool = True,
    recenter_to_origin: bool = True,
) -> dict[str, Any]:
    """Export any single component or subtree (e.g. Spoke_01, Tire_Rivet_01, Wheel_Left) as standalone GLB."""
    src = Path(assembly_path).resolve()
    out = Path(output_glb_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.reset_scene()
    if src.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(src))
    else:
        bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=False, import_shading="NORMALS")

    q = node_name_query.lower()
    target = next((o for o in bpy.data.objects if o.name.lower() == q), None)
    if target is None:
        target = next((o for o in bpy.data.objects if q in o.name.lower()), None)
    if target is None:
        raise ValueError(f"Component node '{node_name_query}' not found in {src.name}")

    objs = _collect_subtree(target) if include_children else [target]
    if recenter_to_origin:
        saved_loc = target.location.copy()
        saved_parent = target.parent
        target.parent = None
        target.location = Vector((0.0, 0.0, 0.0))
        bpy.context.view_layer.update()

    geometry_ops.deselect_all()
    for o in objs:
        o.hide_viewport = False
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out), export_format="GLB", use_selection=True,
        export_yup=True, export_texcoords=True, export_normals=True,
        export_tangents=True, export_materials="EXPORT", export_extras=True,
    )
    tris = sum(fo._count_tris(o) for o in objs if o.type == "MESH")
    verts = sum(len(o.data.vertices) for o in objs if o.type == "MESH")
    return {
        "ok": True,
        "node_name": target.name,
        "exported_objects": len(objs),
        "vertices": int(verts),
        "triangles": int(tris),
        "output_glb_path": str(out),
    }


def make_component_unique_in_assembly(
    blend_path: str,
    node_name_query: str,
    output_blend_path: str = "",
) -> dict[str, Any]:
    """Clone shared mesh datablock on ONE selected instance so it can be edited independently."""
    src = Path(blend_path).resolve()
    dst = Path(output_blend_path).resolve() if output_blend_path else src
    bpy.ops.wm.open_mainfile(filepath=str(src))
    q = node_name_query.lower()
    target = next((o for o in bpy.data.objects if o.type == "MESH" and o.name.lower() == q), None)
    if target is None:
        target = next((o for o in bpy.data.objects if o.type == "MESH" and q in o.name.lower()), None)
    if target is None:
        raise ValueError(f"Mesh node '{node_name_query}' not found.")
    old_name = target.data.name
    old_users = int(target.data.users)
    target.data = target.data.copy()
    target.data.name = f"{old_name}_Unique_{target.name}"
    bpy.ops.wm.save_as_mainfile(filepath=str(dst))
    return {
        "ok": True,
        "node_name": target.name,
        "old_mesh_name": old_name,
        "old_mesh_users": old_users,
        "new_mesh_name": target.data.name,
        "output_blend_path": str(dst),
    }


def replace_component_in_assembly(
    assembly_blend_path: str,
    target_node_query: str,
    replacement_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    replace_all_matching: bool = False,
    match_target_scale: bool = True,
    flip_x_for_right_side: bool = False,
) -> dict[str, Any]:
    """Replace one component node (or all sharing its mesh datablock!) with a library GLB.

    Preserves parent-child socket, orientation, outward cap/inward socket convention & leaves
    all unrelated components untouched.
    """
    src_bl = Path(assembly_blend_path).resolve()
    rep_glb = Path(replacement_glb_path).resolve()
    out_glb = Path(output_glb_path).resolve()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(src_bl))

    q = target_node_query.lower()
    primary = next((o for o in bpy.data.objects if o.name.lower() == q), None)
    if primary is None:
        primary = next((o for o in bpy.data.objects if q in o.name.lower() and "socket" not in o.name.lower()), None)
    if primary is None:
        primary = next((o for o in bpy.data.objects if q in o.name.lower()), None)
    if primary is None:
        raise ValueError(f"Target node '{target_node_query}' not found in {src_bl.name}")

    targets = [primary]
    if replace_all_matching and primary.type == "MESH":
        shared_me = primary.data
        targets = [o for o in bpy.data.objects if o.type == "MESH" and o.data == shared_me]
    elif replace_all_matching and primary.type == "EMPTY":
        # Match wheel siblings ONLY (exclude Socket_* empty attachment markers!)
        if "wheel" in primary.name.lower():
            targets = [
                o
                for o in bpy.data.objects
                if o.type == "EMPTY"
                and o.name.lower().endswith(("_wheel_left", "_wheel_right"))
                and "socket" not in o.name.lower()
            ]

    # Import replacement GLB into temp collection
    temp_col = bpy.data.collections.new("_Forge3D_Temp_Replace")
    bpy.context.scene.collection.children.link(temp_col)
    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(rep_glb), merge_vertices=True, import_shading="NORMALS")
    new_meshes = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
    for o in list(bpy.data.objects):
        if o not in before_objs and o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    if not new_meshes:
        raise ValueError(f"Replacement GLB had zero mesh objects: {rep_glb}")

    geometry_ops.deselect_all()
    for nm in new_meshes:
        nm.select_set(True)
    bpy.context.view_layer.objects.active = new_meshes[0]
    if len(new_meshes) > 1:
        bpy.ops.object.join()
    rep_master = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    # Center replacement mesh geometry around its own bbox center
    pts = [Vector(c) for c in rep_master.bound_box]
    rc = Vector((0.5 * (min(p.x for p in pts) + max(p.x for p in pts)), 0.5 * (min(p.y for p in pts) + max(p.y for p in pts)), 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))))
    rep_ext = Vector((max(p.x for p in pts) - min(p.x for p in pts), max(p.y for p in pts) - min(p.y for p in pts), max(p.z for p in pts) - min(p.z for p in pts)))
    for v in rep_master.data.vertices:
        v.co -= rc
    rep_master.data.update()
    rep_mesh_data = rep_master.data
    bpy.data.objects.remove(rep_master, do_unlink=True)
    bpy.data.collections.remove(temp_col)

    replaced_names: list[str] = []
    for tgt in targets:
        # Compute world bounds of target subtree before removing its children
        sub = _collect_subtree(tgt)
        sub_pts = []
        for s in sub:
            if s.type == "MESH":
                sub_pts.extend([s.matrix_world @ Vector(c) for c in s.bound_box])
        t_ext = Vector((
            max(p.x for p in sub_pts) - min(p.x for p in sub_pts) if sub_pts else rep_ext.x,
            max(p.y for p in sub_pts) - min(p.y for p in sub_pts) if sub_pts else rep_ext.y,
            max(p.z for p in sub_pts) - min(p.z for p in sub_pts) if sub_pts else rep_ext.z,
        ))
        scale_f = 1.0
        if match_target_scale and max(rep_ext) > 1e-5 and max(t_ext) > 1e-5:
            if "wheel" in tgt.name.lower():
                rep_diam = float(max(rep_ext.x, rep_ext.y, rep_ext.z))
                scale_f = float(max(t_ext.y, t_ext.z) / rep_diam)
            else:
                scale_f = float(max(t_ext) / max(rep_ext))

        parent_o = tgt.parent
        loc_o = tgt.location.copy()
        rot_o = tgt.rotation_euler.copy()
        col_o = tgt.users_collection[0] if tgt.users_collection else bpy.context.scene.collection
        is_right = "right" in tgt.name.lower()

        if tgt.type == "MESH":
            tgt.data = rep_mesh_data
            if match_target_scale:
                tgt.scale = Vector((scale_f, scale_f, scale_f))
            replaced_names.append(tgt.name)
        else:
            # Replace subtree children under preserved Empty pivot!
            for ch in list(tgt.children):
                for d in _collect_subtree(ch):
                    if d.name in bpy.data.objects:
                        bpy.data.objects.remove(d, do_unlink=True)
            new_obj = bpy.data.objects.new(f"{tgt.name}_Replaced", rep_mesh_data)
            col_o.objects.link(new_obj)
            # Align thin axis (wheel rotation axis) to X if needed
            rot_fix = Euler((0.0, 0.0, 0.0), "XYZ")
            if "wheel" in tgt.name.lower():
                min_ax = min(range(3), key=lambda i: rep_ext[i])
                if min_ax == 1:
                    rot_fix = Euler((0.0, 0.0, math.pi * 0.5), "XYZ")
                elif min_ax == 2:
                    rot_fix = Euler((0.0, math.pi * 0.5, 0.0), "XYZ")
                if is_right and flip_x_for_right_side:
                    rot_fix.z += math.pi
            _parent_keep_local(new_obj, tgt, (0.0, 0.0, 0.0), (rot_fix.x, rot_fix.y, rot_fix.z))
            new_obj.scale = Vector((scale_f, scale_f, scale_f))
            tgt.parent = parent_o
            tgt.location = loc_o
            tgt.rotation_euler = rot_o
            replaced_names.append(tgt.name)

    if output_blend_path:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(output_blend_path).resolve()))
    bpy.context.view_layer.update()
    export_objs = [o for o in bpy.data.objects if o.type in ("MESH", "EMPTY")]
    exp = mo._export_modular_scene(str(out_glb), output_blend_path, objs_to_export=export_objs)
    return {
        **exp,
        "ok": True,
        "replaced_count": len(replaced_names),
        "replaced_nodes": replaced_names,
    }


def render_component_state_preview(
    assembly_path: str,
    output_glb_path: str,
    *,
    explode_factor: float = 0.0,
    hide_tokens: list[str] | None = None,
    move_offsets: dict[str, list[float]] | None = None,
    rotate_euler_deg: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Export an isolated preview GLB demonstrating exploded, hidden, moved, or rotated states."""
    src = Path(assembly_path).resolve()
    out = Path(output_glb_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.reset_scene()
    if src.suffix.lower() == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(src))
    else:
        bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=False, import_shading="NORMALS")

    h_toks = [t.lower() for t in (hide_tokens or [])]
    keep_objs = []
    for o in bpy.data.objects:
        if any(t in o.name.lower() for t in h_toks):
            o.hide_viewport = True
            continue
        keep_objs.append(o)

    # Apply explode offset radially away from parent pivot
    if explode_factor > 1e-4:
        for o in keep_objs:
            if o.type in ("MESH", "EMPTY"):
                nl = o.name.lower()
                # Elongated weapon explode (applies regardless of parenting)
                if "blade" in nl:
                    o.location.z += 0.24 * explode_factor
                    continue
                if "crossguard" in nl or ("guard" in nl and "wheel" not in nl):
                    o.location.z += 0.05 * explode_factor
                    continue
                if "gem" in nl or "jewel" in nl:
                    o.location.y -= 0.14 * explode_factor
                    o.location.z += 0.05 * explode_factor
                    continue
                if ("grip" in nl or ("handle" in nl and "cart" not in nl and "drawer" not in nl)) and o.type == "MESH":
                    o.location.z -= 0.14 * explode_factor
                    continue
                if "pommel" in nl:
                    o.location.z -= 0.30 * explode_factor
                    continue
            if o.parent is not None and o.type in ("MESH", "EMPTY"):
                nl = o.name.lower()
                if "wheel_left" in nl:
                    o.location.x += 0.35 * explode_factor
                elif "wheel_right" in nl:
                    o.location.x -= 0.35 * explode_factor
                elif "wooden_rim" in nl:
                    o.location.x += 0.16 * explode_factor
                elif "iron_tire" in nl:
                    o.location.x += 0.30 * explode_factor
                elif "outer_metal_cap" in nl:
                    o.location.x += (0.28 if o.location.x >= 0 else -0.28) * explode_factor
                elif "inner_axle_socket" in nl:
                    o.location.x += (-0.22 if o.location.x <= 0 else 0.22) * explode_factor
                elif "spoke_" in nl:
                    ang_dir = Vector((0.0, o.location.y, o.location.z))
                    if ang_dir.length > 1e-4:
                        o.location += ang_dir.normalized() * (0.14 * explode_factor)
                elif "tire_rivet_" in nl:
                    ang_dir = Vector((0.0, o.location.y, o.location.z))
                    if ang_dir.length > 1e-4:
                        o.location += ang_dir.normalized() * (0.22 * explode_factor)
                elif "axle" in nl and "socket" not in nl and "mount" not in nl:
                    o.location.z -= 0.18 * explode_factor
                elif "drawer_" in nl and o.type == "EMPTY":
                    o.location.y -= 0.42 * explode_factor
                elif any(k in nl for k in ("potion_", "mortar_assembly", "open_spellbook", "candlestick", "rolled_scroll")):
                    o.location.z += 0.22 * explode_factor

    for tok, off in (move_offsets or {}).items():
        tl = tok.lower()
        for o in keep_objs:
            if tl in o.name.lower():
                o.location += Vector((float(off[0]), float(off[1]), float(off[2])))
    for tok, rdeg in (rotate_euler_deg or {}).items():
        tl = tok.lower()
        for o in keep_objs:
            if tl in o.name.lower():
                o.rotation_euler.x += math.radians(float(rdeg[0]))
                o.rotation_euler.y += math.radians(float(rdeg[1]))
                o.rotation_euler.z += math.radians(float(rdeg[2]))

    bpy.context.view_layer.update()
    geometry_ops.deselect_all()
    for o in keep_objs:
        if o.type in ("MESH", "EMPTY"):
            o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out), export_format="GLB", use_selection=True,
        export_yup=True, export_texcoords=True, export_normals=True,
        export_tangents=True, export_materials="EXPORT", export_extras=True,
    )
    return {"ok": True, "output_glb_path": str(out), "exported_objects": len(keep_objs)}
