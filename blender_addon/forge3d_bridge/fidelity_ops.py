"""Fidelity-preserving Hybrid modular reconstruction ops for Blender 5.2 (zero pip deps).

Preserves original AI-generated geometry, UVs, and 2K/4K PBR materials wherever practical,
cleanly extracting or rebuilding ONLY components requiring mechanical articulation, genuine
openings, transparency/liquid separation, or contamination removal.

Strictly imports ONLY Python stdlib, `bpy`, `bmesh`, and `mathutils`.
"""

from __future__ import annotations

from collections import deque
import json
import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import geometry_ops
from . import modular_ops as mo


# ---------------------------------------------------------------------------
# Master GLB Preservation, BMesh Slicing, Island Cleanup & Cap UV Helpers
# ---------------------------------------------------------------------------


def _import_source_glb_preserving_materials(src_glb: str | Path) -> tuple[bpy.types.Object, tuple[Vector, Vector]]:
    """Import textured GLB keeping 100% original vertices, UVs, and packed 2K/4K PBR images.

    `merge_vertices=True` welds coincident geometric vertices split by xatlas UV seams so
    island filtering never discards UV-charted surface patches; Blender keeps UVs per loop
    so all UV seams & 2K/4K PBR textures remain 100% intact!
    """
    geometry_ops.purge_stale_gltf_node_groups()
    src = Path(src_glb).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source GLB not found: {src}")
    bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=True, import_shading="NORMALS")
    meshes = geometry_ops.get_mesh_objects()
    if not meshes:
        raise ValueError(f"No mesh objects imported from {src}")

    # Apply transforms cleanly and join if multiple mesh primitives exist
    geometry_ops.ensure_object_mode()
    geometry_ops.deselect_all()
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    master = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Remove any non-mesh empties brought in from source GLB
    for o in list(bpy.data.objects):
        if o != master and o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()

    pts = [master.matrix_world @ Vector(c) for c in master.bound_box]
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return master, (bmin, bmax)


def _count_tris(obj: bpy.types.Object) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)


def _filter_small_islands_bm(
    bm: bmesh.types.BMesh,
    *,
    keep_largest_only: bool = False,
    min_faces: int = 24,
) -> int:
    """Fast O(V+F) BFS island filter deleting floating wheel/prop shards."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    visited: set[int] = set()
    islands: list[list[bmesh.types.BMVert]] = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp: list[bmesh.types.BMVert] = []
        q = deque([v])
        visited.add(v.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                ov = e.other_vert(cur)
                if ov.index not in visited:
                    visited.add(ov.index)
                    q.append(ov)
        islands.append(comp)
    if not islands:
        return 0
    if keep_largest_only:
        largest = max(islands, key=len)
        largest_ids = {v.index for v in largest}
        to_del = [v for v in bm.verts if v.index not in largest_ids]
    else:
        to_del = []
        for comp in islands:
            f_set = {f for v in comp for f in v.link_faces}
            if len(f_set) < min_faces:
                to_del.extend(comp)
    removed = len(to_del)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    return removed


def _cap_open_loops_with_mat(
    bm: bmesh.types.BMesh,
    *,
    cap_mat_idx: int,
    uv_scale: float = 1.6,
    max_edges: int = 500,
) -> list[bmesh.types.BMFace]:
    """Cap newly cut open boundary loops cleanly, orient ONLY new cap faces, and assign planar box UVs."""
    bm.edges.ensure_lookup_table()
    open_edges = [e for e in bm.edges if e.is_boundary]
    if not open_edges:
        return []
    before_faces = set(bm.faces)
    try:
        bmesh.ops.holes_fill(bm, edges=open_edges, sides=max_edges)
    except Exception:
        pass
    bm.edges.ensure_lookup_table()
    new_faces = [f for f in bm.faces if f not in before_faces and f.is_valid]
    if new_faces:
        try:
            bmesh.ops.triangulate(bm, faces=new_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
        except Exception:
            pass
    # Collect final valid cap faces after triangulation
    cap_faces = [f for f in bm.faces if f not in before_faces and f.is_valid]
    if not cap_faces:
        return []
    # Compute mesh centroid to orient cap faces consistently outward without touching preserved faces!
    bm.verts.ensure_lookup_table()
    mesh_center = Vector((0.0, 0.0, 0.0))
    if bm.verts:
        for v in bm.verts:
            mesh_center += v.co
        mesh_center /= float(len(bm.verts))
    uv_layer = bm.loops.layers.uv.active
    for f in cap_faces:
        f.material_index = int(cap_mat_idx)
        f.normal_update()
        # Orient cap outward away from mesh centroid (never flips preserved original geometry!)
        out_dir = f.calc_center_median() - mesh_center
        if out_dir.length > 1e-6 and f.normal.dot(out_dir) < 0.0:
            f.normal_flip()
            f.normal_update()
        if uv_layer is not None:
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in f.loops:
                co = loop.vert.co
                if az >= ax and az >= ay:
                    loop[uv_layer].uv = (co.x * uv_scale + 0.5, co.y * uv_scale + 0.5)
                elif ax >= ay:
                    loop[uv_layer].uv = (co.y * uv_scale + 0.5, co.z * uv_scale + 0.5)
                else:
                    loop[uv_layer].uv = (co.x * uv_scale + 0.5, co.z * uv_scale + 0.5)
    return cap_faces


def _apply_planar_uv_bm(bm: bmesh.types.BMesh, uv_scale: float = 1.0) -> None:
    """Assign clean box UVs onto active UV layer for newly constructed bmesh geometry."""
    uv_layer = bm.loops.layers.uv.verify()
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * uv_scale + 0.5, co.y * uv_scale + 0.5)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * uv_scale + 0.5, co.z * uv_scale + 0.5)
            else:
                loop[uv_layer].uv = (co.x * uv_scale + 0.5, co.z * uv_scale + 0.5)


def _extract_zone_object(
    src_obj: bpy.types.Object,
    name: str,
    keep_face_fn: Any,
    *,
    bisect_planes: list[tuple[Vector, Vector]] | None = None,
    cap_mat: bpy.types.Material | None = None,
    keep_largest_only: bool = False,
    min_island_faces: int = 18,
    collection: bpy.types.Collection | None = None,
    flat_bottom_z: float | None = None,
    uv_scale: float = 1.6,
) -> tuple[bpy.types.Object, int]:
    """Duplicate master preserving all UVs/materials, slice cleanly, delete unwanted zone & cap."""
    me_dup = src_obj.data.copy()
    me_dup.name = f"Mesh_{name}"
    bm = bmesh.new()
    try:
        bm.from_mesh(me_dup)
        if bisect_planes:
            for co, no in bisect_planes:
                geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
                bmesh.ops.bisect_plane(
                    bm,
                    geom=geom_all,
                    dist=1e-5,
                    plane_co=co,
                    plane_no=no,
                    clear_outer=False,
                    clear_inner=False,
                )
        bm.faces.ensure_lookup_table()
        del_faces = [f for f in bm.faces if not keep_face_fn(f)]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        bm.verts.ensure_lookup_table()
        orphan_verts = [v for v in bm.verts if not v.link_faces]
        if orphan_verts:
            bmesh.ops.delete(bm, geom=orphan_verts, context="VERTS")
        _filter_small_islands_bm(bm, keep_largest_only=keep_largest_only, min_faces=min_island_faces)
        if flat_bottom_z is not None:
            bm.edges.ensure_lookup_table()
            for v in bm.verts:
                if v.is_boundary and abs(v.co.z - flat_bottom_z) < 0.04:
                    v.co.z = float(flat_bottom_z)

        cap_idx = len(me_dup.materials)
        if cap_mat is not None:
            me_dup.materials.append(cap_mat)
            _cap_open_loops_with_mat(bm, cap_mat_idx=cap_idx, uv_scale=uv_scale)
        # CRITICAL: Do NOT call bmesh.ops.recalc_face_normals on preserved original faces!
        # That flips outward normals inside-out on merged UV-split AI meshes, causing black blotches.
        bm.normal_update()
        bm.to_mesh(me_dup)
        me_dup.update()
    finally:
        bm.free()

    obj = bpy.data.objects.new(name, me_dup)
    tgt = collection or bpy.context.scene.collection
    tgt.objects.link(obj)
    return obj, _count_tris(obj)


def _bisect_slice_axis_obj(
    src_obj: bpy.types.Object,
    name: str,
    axis_idx: int,
    lo_v: float | None,
    hi_v: float | None,
    cap_mat: bpy.types.Material | None = None,
    *,
    collection: bpy.types.Collection | None = None,
    keep_largest_only: bool = True,
) -> tuple[bpy.types.Object, int]:
    """Slice a textured mesh cleanly between [lo_v, hi_v] along axis X(0)/Y(1)/Z(2) with manifold caps."""
    planes: list[tuple[Vector, Vector]] = []
    n_pos = Vector((1.0 if axis_idx == 0 else 0.0, 1.0 if axis_idx == 1 else 0.0, 1.0 if axis_idx == 2 else 0.0))
    if lo_v is not None:
        co = Vector((lo_v if axis_idx == 0 else 0.0, lo_v if axis_idx == 1 else 0.0, lo_v if axis_idx == 2 else 0.0))
        planes.append((co, n_pos))
    if hi_v is not None:
        co = Vector((hi_v if axis_idx == 0 else 0.0, hi_v if axis_idx == 1 else 0.0, hi_v if axis_idx == 2 else 0.0))
        planes.append((co, n_pos))

    eps = 2e-4

    def _keep(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()[axis_idx]
        if lo_v is not None and c < lo_v - eps:
            return False
        if hi_v is not None and c > hi_v + eps:
            return False
        return True

    return _extract_zone_object(
        src_obj,
        name,
        _keep,
        bisect_planes=planes,
        cap_mat=cap_mat,
        keep_largest_only=keep_largest_only,
        collection=collection,
    )


def _new_obj_with_custom_uv(
    name: str,
    bm: bmesh.types.BMesh,
    mats: list[bpy.types.Material],
    collection: bpy.types.Collection,
    smooth: bool = True,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    if smooth:
        geometry_ops.set_smooth_shading(obj)
    return obj


# ---------------------------------------------------------------------------
# High-Detail Beveled 8-Spoke Wheel Builder (Proper Radial/Tangential UVs!)
# ---------------------------------------------------------------------------


def _build_fidelity_spoked_wheel_mesh(
    name: str,
    *,
    radius: float,
    width: float,
    spoke_count: int = 8,
    rim_thickness: float = 0.062,
    iron_tire_thickness: float = 0.017,
    hub_radius: float = 0.095,
    wood_mat: bpy.types.Material,
    wood_dark_mat: bpy.types.Material,
    iron_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a high-detail beveled 8-spoke medieval wheel centered at (0,0,0), axis = X.

    Features genuine open spaces, chamfered wood felloe arcs with recessed join lines,
    tapered beveled spokes with hub/rim tenon collars, turned multi-tier hub + iron
    compression bands + domed hub cap + hex axle pin, beveled iron tire & 16 domed rivets.
    Wood UVs follow tangential felloe arc and radial spoke length for natural timber grain!
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    def _stamp_uv(faces: list[bmesh.types.BMFace], scale: float = 1.8) -> None:
        for f in faces:
            if not f.is_valid:
                continue
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for lp in f.loops:
                co = lp.vert.co
                if az >= ax and az >= ay:
                    lp[uv_layer].uv = (co.x * scale + 0.5, co.y * scale + 0.5)
                elif ax >= ay:
                    lp[uv_layer].uv = (co.y * scale + 0.5, co.z * scale + 0.5)
                else:
                    lp[uv_layer].uv = (co.x * scale + 0.5, co.z * scale + 0.5)

    r_wood_out = max(0.10, radius - iron_tire_thickness)
    r_wood_in = max(hub_radius * 1.45, r_wood_out - rim_thickness)

    # 1. Beveled wooden felloe ring (64 segments, chamfered profile around cross-section!)
    segs = 64
    hw = width * 0.5
    cham = min(0.009, width * 0.14)
    profile_xr = [
        (-hw, r_wood_in + cham),
        (-hw + cham, r_wood_in),
        (hw - cham, r_wood_in),
        (hw, r_wood_in + cham),
        (hw, r_wood_out - cham * 0.5),
        (-hw, r_wood_out - cham * 0.5),
    ]
    rings_f: list[list[bmesh.types.BMVert]] = []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        rings_f.append([bm.verts.new((px, pr * ca, pr * sa)) for px, pr in profile_xr])
    n_pr = len(profile_xr)
    felloe_faces: list[bmesh.types.BMFace] = []
    for i in range(segs):
        j = (i + 1) % segs
        u0 = (i / segs) * 4.0
        u1 = ((i + 1) / segs) * 4.0
        for p in range(n_pr):
            q = (p + 1) % n_pr
            f = bm.faces.new((rings_f[i][p], rings_f[j][p], rings_f[j][q], rings_f[i][q]))
            f.material_index = 0
            v0, v1 = p / n_pr, (p + 1) / n_pr
            f.loops[0][uv_layer].uv = (v0, u0)
            f.loops[1][uv_layer].uv = (v0, u1)
            f.loops[2][uv_layer].uv = (v1, u1)
            f.loops[3][uv_layer].uv = (v1, u0)
            felloe_faces.append(f)

    # 2. Outer beveled forged-iron tire rim (slightly wider lip wrapping felloe!)
    thw = hw * 1.09
    tcham = min(0.005, iron_tire_thickness * 0.35)
    tire_prof = [
        (-thw, r_wood_out - 0.003),
        (thw, r_wood_out - 0.003),
        (thw, radius - tcham),
        (thw - tcham, radius),
        (-thw + tcham, radius),
        (-thw, radius - tcham),
    ]
    rings_t: list[list[bmesh.types.BMVert]] = []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        rings_t.append([bm.verts.new((px, pr * ca, pr * sa)) for px, pr in tire_prof])
    n_tp = len(tire_prof)
    for i in range(segs):
        j = (i + 1) % segs
        u0 = (i / segs) * 4.5
        u1 = ((i + 1) / segs) * 4.5
        for p in range(n_tp):
            q = (p + 1) % n_tp
            f = bm.faces.new((rings_t[i][p], rings_t[j][p], rings_t[j][q], rings_t[i][q]))
            f.material_index = 2
            v0, v1 = p / n_tp, (p + 1) / n_tp
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    # 3. 16 Domed forged-iron outer tire rivets + 8 felloe side-joint iron strap bolts
    for i in range(spoke_count * 2):
        ang = (2.0 * math.pi * i) / (spoke_count * 2)
        cy = (radius + 0.002) * math.cos(ang)
        cz = (radius + 0.002) * math.sin(ang)
        xf = Matrix.Translation(Vector((0.0, cy, cz)))
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=max(0.007, iron_tire_thickness * 0.55), matrix=xf)
        rf = list({f for v in ret["verts"] for f in v.link_faces})
        mo._set_faces_mat(bm, rf, 2)
        _stamp_uv(rf, 3.0)
        if i % 2 == 0:
            rmid = 0.5 * (r_wood_in + r_wood_out)
            for sx in (-1.0, 1.0):
                xf2 = Matrix.Translation(Vector((sx * (hw + 0.002), rmid * math.cos(ang), rmid * math.sin(ang))))
                ret2 = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=max(0.0075, width * 0.085), matrix=xf2)
                rf2 = list({f for v in ret2["verts"] for f in v.link_faces})
                mo._set_faces_mat(bm, rf2, 2)
                _stamp_uv(rf2, 3.0)

    # 4. 8 Sculpted tapered beveled wooden spokes + flared hub/felloe tenon collars
    sp_len = (r_wood_in + 0.012) - (hub_radius - 0.012)
    r_mid = 0.5 * ((r_wood_in + 0.012) + (hub_radius - 0.012))
    sp_w_hub = max(0.024, radius * 0.072)
    sp_t_hub = max(0.020, width * 0.52)
    for i in range(spoke_count):
        ang = (2.0 * math.pi * i) / spoke_count
        # Main tapered chamfered spoke aligned along radial direction
        xf_rot = Euler((ang - math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
        xf_sp = Matrix.Translation(Vector((0.0, r_mid * math.cos(ang), r_mid * math.sin(ang)))) @ xf_rot
        # 4-station octagonal/chamfered spoke prism with subtle taper & central swell
        stations = [
            (-sp_len * 0.50, sp_t_hub * 0.92, sp_w_hub * 0.94),
            (-sp_len * 0.30, sp_t_hub * 0.80, sp_w_hub * 0.80),
            (sp_len * 0.28, sp_t_hub * 0.68, sp_w_hub * 0.68),
            (sp_len * 0.50, sp_t_hub * 0.78, sp_w_hub * 0.78),
        ]
        s_rings = []
        for sz, rx, ry in stations:
            pts_o = [
                (-rx * 0.62, -ry), (rx * 0.62, -ry),
                (rx, -ry * 0.62), (rx, ry * 0.62),
                (rx * 0.62, ry), (-rx * 0.62, ry),
                (-rx, ry * 0.62), (-rx, -ry * 0.62),
            ]
            s_rings.append([bm.verts.new(xf_sp @ Vector((px, py, sz))) for px, py in pts_o])
        for si in range(len(s_rings) - 1):
            r0, r1 = s_rings[si], s_rings[si + 1]
            v0, v1 = si / (len(s_rings) - 1), (si + 1) / (len(s_rings) - 1)
            for k in range(8):
                k2 = (k + 1) % 8
                f = bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
                f.material_index = 0
                f.loops[0][uv_layer].uv = (k / 8.0, v0 * 1.4)
                f.loops[1][uv_layer].uv = ((k + 1) / 8.0, v0 * 1.4)
                f.loops[2][uv_layer].uv = ((k + 1) / 8.0, v1 * 1.4)
                f.loops[3][uv_layer].uv = (k / 8.0, v1 * 1.4)
        # Iron ferrule collar near felloe joint for crisp medieval craft detail
        fc_r = r_wood_in - 0.012
        xf_col = Matrix.Translation(Vector((0.0, fc_r * math.cos(ang), fc_r * math.sin(ang)))) @ xf_rot
        col_f = mo._add_bm_box(bm, (0.0, 0.0, 0.0), (sp_t_hub * 1.56, sp_w_hub * 1.58, 0.018), mat_idx=1, bevel=0.002)
        for v in {vv for ff in col_f for vv in ff.verts}:
            v.co = xf_col @ v.co
        _stamp_uv(col_f, 2.5)

    # 5. Multi-tier turned wooden hub barrel + iron compression bands + domed hub cap + hex axle nut
    hub_len = width * 1.88
    hub_segs = 32
    hub_prof = [
        (-hub_len * 0.50, hub_radius * 0.72),
        (-hub_len * 0.44, hub_radius * 0.88),
        (-hub_len * 0.24, hub_radius * 1.06),
        (hub_len * 0.24, hub_radius * 1.06),
        (hub_len * 0.44, hub_radius * 0.88),
        (hub_len * 0.50, hub_radius * 0.72),
    ]
    h_rings = []
    for px, pr in hub_prof:
        h_rings.append([bm.verts.new((px, pr * math.cos(2 * math.pi * i / hub_segs), pr * math.sin(2 * math.pi * i / hub_segs))) for i in range(hub_segs)])
    for si in range(len(h_rings) - 1):
        for i in range(hub_segs):
            j = (i + 1) % hub_segs
            f = bm.faces.new((h_rings[si][i], h_rings[si][j], h_rings[si + 1][j], h_rings[si + 1][i]))
            f.material_index = 1
            f.loops[0][uv_layer].uv = (si / 5.0, i / hub_segs * 2.0)
            f.loops[1][uv_layer].uv = (si / 5.0, (i + 1) / hub_segs * 2.0)
            f.loops[2][uv_layer].uv = ((si + 1) / 5.0, (i + 1) / hub_segs * 2.0)
            f.loops[3][uv_layer].uv = ((si + 1) / 5.0, i / hub_segs * 2.0)
    bm.faces.new(list(reversed(h_rings[0]))).material_index = 1
    bm.faces.new(list(h_rings[-1])).material_index = 1

    # Iron hub compression bands & domed outer cap
    for bx, br in ((-hub_len * 0.34, hub_radius * 0.99), (hub_len * 0.34, hub_radius * 0.99)):
        bf = mo._add_bm_cyl(bm, (bx, 0.0, 0.0), br, br, width * 0.24, segments=32, axis="X", mat_idx=2)
        _stamp_uv(bf, 2.4)
    for sx in (-1.0, 1.0):
        cf = mo._add_bm_cyl(bm, (sx * (hub_len * 0.50 + 0.012), 0.0, 0.0), hub_radius * 0.66, hub_radius * 0.52, 0.032, segments=20, axis="X", mat_idx=2)
        _stamp_uv(cf, 2.6)
        nf = mo._add_bm_cyl(bm, (sx * (hub_len * 0.50 + 0.032), 0.0, 0.0), hub_radius * 0.30, hub_radius * 0.26, 0.026, segments=6, axis="X", mat_idx=2)
        _stamp_uv(nf, 3.0)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(wood_mat)
    me.materials.append(wood_dark_mat)
    me.materials.append(iron_mat)
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    return me


def _make_harmonized_mats(tlib: dict[str, dict[str, str]], prefix: str) -> dict[str, bpy.types.Material]:
    return {
        "wheel_wood": mo._make_pbr_mat(f"{prefix}_Wheel_Wood", (0.48, 0.31, 0.17), roughness=0.76, specular=0.34, tex_set=tlib.get("wheel_wood") or tlib.get("wood"), uv_scale=1.2),
        "wood": mo._make_pbr_mat(f"{prefix}_Wood", (0.48, 0.31, 0.17), roughness=0.78, specular=0.34, tex_set=tlib.get("wood"), uv_scale=1.3),
        "wood_dark": mo._make_pbr_mat(f"{prefix}_Wood_Dark", (0.28, 0.18, 0.10), roughness=0.84, specular=0.30, tex_set=tlib.get("wood_dark"), uv_scale=1.3),
        "iron": mo._make_pbr_mat(f"{prefix}_Forged_Iron", (0.22, 0.22, 0.24), roughness=0.44, metallic=0.86, specular=0.68, tex_set=tlib.get("forged_iron"), uv_scale=1.8),
        "steel": mo._make_pbr_mat(f"{prefix}_Brushed_Steel", (0.72, 0.75, 0.79), roughness=0.24, metallic=0.92, specular=0.86, tex_set=tlib.get("brushed_steel"), uv_scale=1.6),
        "brass": mo._make_pbr_mat(f"{prefix}_Brass", (0.78, 0.60, 0.22), roughness=0.26, metallic=0.90, specular=0.84, tex_set=tlib.get("brass_gold"), uv_scale=1.8),
        "stone": mo._make_pbr_mat(f"{prefix}_Stone", (0.38, 0.38, 0.40), roughness=0.82, specular=0.32, tex_set=tlib.get("stone"), uv_scale=2.0),
        "leather": mo._make_pbr_mat(f"{prefix}_Leather", (0.30, 0.16, 0.09), roughness=0.64, specular=0.40, tex_set=tlib.get("leather"), uv_scale=2.0),
        "parchment": mo._make_pbr_mat(f"{prefix}_Parchment", (0.87, 0.79, 0.61), roughness=0.88, specular=0.22, tex_set=tlib.get("parchment"), uv_scale=1.5),
    }


# ---------------------------------------------------------------------------
# 1. Fidelity-Preserving Medieval Cart (Keep Original 2K Body + Crisp 8-Spoke Wheels!)
# ---------------------------------------------------------------------------


def reconstruct_wheeled_assembly_fidelity(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Cart",
    candidates: list[dict[str, Any]] | None = None,
    triangle_budgets: dict[str, int] | None = None,
    texture_library_dir: str = "",
) -> dict[str, Any]:
    """Preserve original 2K AI cargo body/iron/handles intact; cleanly replace ONLY fused wheels."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    cands = candidates or []
    wl = mo._cand_by_key(cands, "wheel_left") or {}
    wp = wl.get("extra_params") or {}
    body_c = mo._cand_by_key(cands, "cargo_body") or {}
    bp = body_c.get("extra_params") or {}

    radius = float(wp.get("radius", 0.40))
    width = float(wp.get("width", 0.09))
    spoke_count = int(wp.get("spoke_count", 8))
    rim_t = max(0.048, float(wp.get("rim_thickness", radius * 0.15)))
    tire_t = max(0.013, float(wp.get("iron_tire_thickness", radius * 0.042)))
    hub_r = max(0.072, float(wp.get("hub_radius", radius * 0.22)))
    det_wheel_cx = float(wp.get("center_x", 0.64))
    axle_y = float(wp.get("axle_y", 0.37))
    det_cut_x = float(bp.get("body_cut_x", 0.55))

    col = mo._make_collection(f"Forge3D_Fidelity_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = _make_harmonized_mats(tlib, f"Mat_{asset_name}")

    master, (bmin, bmax) = _import_source_glb_preserving_materials(source_glb_path)
    orig_tris = _count_tris(master)

    # Determine precise body_cut_x just inboard of fused outer wheels by scanning X extent
    # strictly in the lower wheel zone (z < bmin.z + 1.15 * radius, near axle_y)!
    # Above the wheel top rail / handles stay untouched!
    z_floor = float(bmin.z)
    axle_z = z_floor + radius
    wheel_r_excl = radius * 1.12

    # Measure cargo body half-width strictly ABOVE the wheel tops (pure wall planks + iron straps!)
    total_h = max(bmax.z - bmin.z, 1e-4)
    z_wall_lo = max(axle_z + radius * 1.16, bmax.z - 0.18 * total_h)
    z_wall_hi = bmax.z
    wall_xs = [
        abs(v.co.x)
        for v in master.data.vertices
        if z_wall_lo <= v.co.z <= z_wall_hi and abs(v.co.y - axle_y) < radius * 1.35
    ]
    if len(wall_xs) >= 60:
        wall_xs.sort()
        upper_body_hw = float(wall_xs[int(len(wall_xs) * 0.96)])
        # Cut right outside the pure cargo wall face (strips 100% of fused wheel + hub!)
        body_cut_x = max(0.32, upper_body_hw + 0.004)
    else:
        upper_body_hw = det_cut_x
        body_cut_x = max(0.32, det_cut_x)

    # Also allow slightly higher wheel clearance cylinder so top rim lip near wall is completely gone
    wheel_r_excl = radius * 1.16

    # Cleanly bisect at +body_cut_x and -body_cut_x ONLY removing faces outside body_cut_x
    # that are within the wheel cylindrical zone around (axle_y, axle_z) (keeps any wider upper rim flare!)
    bisect_planes = [
        (Vector((body_cut_x, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
        (Vector((-body_cut_x, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
    ]

    def _keep_cart_body(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()
        if abs(c.x) <= body_cut_x + 1e-4:
            # Also trim any tiny lowest fused rim tip hanging beneath axle center at outer wall edge
            return True
        # Outside body_cut_x: drop ANY face inside the wheel zone (radius*1.18 around axle OR below deck rail!)
        dy = c.y - axle_y
        dz = c.z - axle_z
        if math.hypot(dy, dz) <= wheel_r_excl:
            return False
        if c.z < axle_z + radius * 1.04 and abs(dy) <= radius * 1.15:
            return False
        return True

    obj_body, body_tris = _extract_zone_object(
        master,
        f"{asset_name}_CargoBody",
        _keep_cart_body,
        bisect_planes=bisect_planes,
        cap_mat=hmats["wood_dark"],
        keep_largest_only=True,
        min_island_faces=24,
        collection=col,
    )
    # Remove source master now that extracted body holds its own mesh copy
    bpy.data.objects.remove(master, do_unlink=True)

    # Measure ACTUAL preserved body outer X within wheel Z-zone to guarantee positive clearance!
    body_pts_wheel_z = [
        abs(v.co.x)
        for v in obj_body.data.vertices
        if math.hypot(v.co.y - axle_y, v.co.z - axle_z) <= radius * 1.08
    ]
    actual_body_hw = max(body_pts_wheel_z) if body_pts_wheel_z else body_cut_x

    # Build ONE high-detail beveled 8-spoke wheel mesh & INSTANCE it to Left & Right!
    wheel_mesh = _build_fidelity_spoked_wheel_mesh(
        f"Mesh_{asset_name}_Wheel_Shared",
        radius=radius,
        width=width,
        spoke_count=spoke_count,
        rim_thickness=rim_t,
        iron_tire_thickness=tire_t,
        hub_radius=hub_r,
        wood_mat=hmats["wheel_wood"],
        wood_dark_mat=hmats["wood_dark"],
        iron_mat=hmats["iron"],
    )
    wheel_tris = sum(max(0, len(p.vertices) - 2) for p in wheel_mesh.polygons)
    wheel_half_extent_x = max(abs(v.co.x) for v in wheel_mesh.vertices) if wheel_mesh.vertices else width * 0.94

    # Place wheel center strictly clear of actual preserved body X-extent using REAL wheel mesh width!
    hub_half_len = wheel_half_extent_x
    wheel_cx = max(det_wheel_cx, actual_body_hw + wheel_half_extent_x + 0.026)

    # Build fitted Axle beam centered symmetrically at (0,0,0) so axle_center_offset_error == 0.0!
    bm_ax = bmesh.new()
    axle_span = (wheel_cx + wheel_half_extent_x * 0.88) * 2.0
    axle_r = max(0.030, hub_r * 0.44)
    mo._add_bm_cyl(bm_ax, (0.0, 0.0, 0.0), axle_r, axle_r, axle_span, segments=28, axis="X", mat_idx=0)
    # Centered axle bolster sleeve & iron collars (zero vertical bbox offset!)
    mo._add_bm_box(bm_ax, (0.0, 0.0, 0.0), (actual_body_hw * 1.88, axle_r * 2.3, axle_r * 2.1), mat_idx=0, bevel=0.008)
    for sx in (-1.0, 1.0):
        mo._add_bm_cyl(bm_ax, (sx * actual_body_hw * 0.72, 0.0, 0.0), axle_r * 1.24, axle_r * 1.24, 0.068, segments=24, axis="X", mat_idx=1)
        mo._add_bm_cyl(bm_ax, (sx * (wheel_cx - wheel_half_extent_x - 0.012), 0.0, 0.0), axle_r * 1.18, axle_r * 1.18, 0.030, segments=24, axis="X", mat_idx=1)
    _apply_planar_uv_bm(bm_ax, uv_scale=1.5)
    obj_axle = _new_obj_with_custom_uv(f"{asset_name}_Axle", bm_ax, [hmats["wood_dark"], hmats["iron"]], col, smooth=True)
    obj_axle.location = Vector((0.0, axle_y, axle_z))
    obj_axle.parent = obj_body
    obj_axle.matrix_parent_inverse = obj_body.matrix_world.inverted()

    obj_wl = bpy.data.objects.new(f"{asset_name}_Wheel_Left", wheel_mesh)
    obj_wl.location = Vector((wheel_cx, axle_y, axle_z))
    col.objects.link(obj_wl)
    obj_wl.parent = obj_body
    obj_wl.matrix_parent_inverse = obj_body.matrix_world.inverted()

    obj_wr = bpy.data.objects.new(f"{asset_name}_Wheel_Right", wheel_mesh)
    obj_wr.location = Vector((-wheel_cx, axle_y, axle_z))
    col.objects.link(obj_wr)
    obj_wr.parent = obj_body
    obj_wr.matrix_parent_inverse = obj_body.matrix_world.inverted()

    # Sockets / attachment empties
    s_l = mo._make_socket("wheel_left", (wheel_cx, axle_y, axle_z), parent=obj_body, collection=col, extras={"relationship": "rotational_axle", "axis": [1, 0, 0], "wheel_radius": round(radius, 5), "physics_detachable": True})
    s_r = mo._make_socket("wheel_right", (-wheel_cx, axle_y, axle_z), parent=obj_body, collection=col, extras={"relationship": "rotational_axle", "axis": [1, 0, 0], "wheel_radius": round(radius, 5), "physics_detachable": True})
    s_ax = mo._make_socket("axle", (0.0, axle_y, axle_z), parent=obj_body, collection=col, extras={"relationship": "rigid_socket"})

    bpy.context.view_layer.update()
    export_objs = [obj_body, obj_axle, obj_wl, obj_wr, s_l, s_r, s_ax]
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=export_objs)

    retention_pct = round(100.0 * body_tris / max(orig_tris, 1), 1)
    return {
        **exp,
        "reconstruction_profile": "fidelity_hybrid",
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(body_tris),
        "geometry_retention_pct": retention_pct,
        "wheel_unique_triangles": int(wheel_tris),
        "wheel_radius": round(radius, 5),
        "wheel_center_x": round(wheel_cx, 5),
        "actual_body_cut_x": round(actual_body_hw, 5),
        "wheel_body_clearance": round(wheel_cx - hub_half_len - actual_body_hw, 5),
        "spoke_count": spoke_count,
        "instanced_wheels": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Fidelity-Preserving Alchemy Workbench (Original 2K Structure + Real Drawers & Props!)
# ---------------------------------------------------------------------------


def _build_potion_flask(
    name: str,
    location: tuple[float, float, float],
    height: float,
    radius: float,
    liquid_rgb: tuple[float, float, float],
    shape: str,
    cork_mat: bpy.types.Material,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    mat_glass = mo._make_pbr_mat(
        f"Mat_Glass_{name}",
        (min(1.0, liquid_rgb[0] * 0.25 + 0.72), min(1.0, liquid_rgb[1] * 0.25 + 0.72), min(1.0, liquid_rgb[2] * 0.25 + 0.72)),
        roughness=0.04, metallic=0.0, transmission=0.88, alpha=0.16, ior=1.50, coat=0.85, specular=0.95,
    )
    mat_liq = mo._make_pbr_mat(
        f"Mat_Liquid_{name}",
        liquid_rgb, roughness=0.08, metallic=0.0, transmission=0.15, alpha=0.96, ior=1.36,
        emission_rgb=liquid_rgb, emission_strength=0.45,
    )
    bm = bmesh.new()
    if shape == "tall_bottle":
        g_prof = [(radius * 0.56, 0.0), (radius * 0.78, height * 0.08), (radius * 0.80, height * 0.54), (radius * 0.34, height * 0.70), (radius * 0.32, height * 0.89), (radius * 0.42, height * 0.93)]
        l_prof = [(radius * 0.50, 0.012), (radius * 0.69, height * 0.09), (radius * 0.70, height * 0.48)]
    elif shape == "squat_jar":
        g_prof = [(radius * 0.68, 0.0), (radius * 1.02, height * 0.20), (radius * 0.98, height * 0.58), (radius * 0.54, height * 0.76), (radius * 0.50, height * 0.89), (radius * 0.60, height * 0.93)]
        l_prof = [(radius * 0.60, 0.012), (radius * 0.90, height * 0.20), (radius * 0.86, height * 0.48)]
    else:
        g_prof = [(radius * 0.52, 0.0), (radius * 0.98, height * 0.22), (radius * 1.00, height * 0.42), (radius * 0.62, height * 0.64), (radius * 0.30, height * 0.74), (radius * 0.30, height * 0.89), (radius * 0.40, height * 0.93)]
        l_prof = [(radius * 0.45, 0.012), (radius * 0.86, height * 0.22), (radius * 0.87, height * 0.42), (radius * 0.64, height * 0.52)]
    mo._add_bm_lathe_z(bm, g_prof, segments=32, mat_idx=0, cap_bottom=True, cap_top=False)
    mo._add_bm_lathe_z(bm, l_prof, segments=28, mat_idx=1, cap_bottom=True, cap_top=True)
    mo._add_bm_cyl(bm, (0.0, 0.0, height * 0.93), radius * 0.27, radius * 0.34, height * 0.14, segments=20, mat_idx=2)
    _apply_planar_uv_bm(bm, uv_scale=2.0)
    obj = _new_obj_with_custom_uv(name, bm, [mat_glass, mat_liq, cork_mat], col, smooth=True)
    obj.location = Vector(location)
    obj.parent = parent
    obj.matrix_parent_inverse = parent.matrix_world.inverted()
    return obj


def reconstruct_workbench_assembly_fidelity(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Workbench",
    candidates: list[dict[str, Any]] | None = None,
    triangle_budgets: dict[str, int] | None = None,
    texture_library_dir: str = "",
) -> dict[str, Any]:
    """Preserve original 2K workbench frame, hutch & sculpted props while creating real hollow drawers & clean glass bottles."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    cands = candidates or []
    frame_c = mo._cand_by_key(cands, "workbench_frame") or {}
    fp = frame_c.get("extra_params") or {}

    col = mo._make_collection(f"Forge3D_Fidelity_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = _make_harmonized_mats(tlib, f"Mat_{asset_name}")
    mat_cork = mo._make_pbr_mat(f"Mat_{asset_name}_Cork", (0.58, 0.42, 0.24), roughness=0.92, specular=0.18)

    master, (bmin, bmax) = _import_source_glb_preserving_materials(source_glb_path)
    orig_tris = _count_tris(master)
    w = float(bmax.x - bmin.x)
    d = float(bmax.y - bmin.y)
    h = float(bmax.z - bmin.z)
    cx = 0.5 * (bmin.x + bmax.x)
    cy = 0.5 * (bmin.y + bmax.y)

    main_z = float(fp.get("main_deck_z", bmin.z + 0.52 * h))
    upper_z = float(fp.get("upper_deck_z", bmin.z + 0.80 * h))
    lower_z = float(fp.get("lower_deck_z", bmin.z + 0.16 * h))

    # Extract original sculpted props from their zones cleanly (preserving 2K painted textures!)
    prop_objs: list[bpy.types.Object] = []
    excluded_boxes: list[tuple[float, float, float, float, float, float]] = []
    preserved_tris = 0

    def _try_extract_prop(key: str, out_name: str, z_base: float, pad_xy: float = 0.0) -> bpy.types.Object | None:
        nonlocal preserved_tris
        cc = mo._cand_by_key(cands, key)
        if not cc:
            return None
        pmin = cc.get("bounds_min_blender")
        pmax = cc.get("bounds_max_blender")
        if not pmin or not pmax:
            return None
        x0, x1 = float(pmin[0]) - pad_xy, float(pmax[0]) + pad_xy
        y0, y1 = float(pmin[1]) - pad_xy, float(pmax[1]) + pad_xy
        z0, z1 = float(z_base) + 0.004, float(pmax[2]) + 0.04
        # Check if enough original vertices live in this zone
        inside_v = [v for v in master.data.vertices if x0 <= v.co.x <= x1 and y0 <= v.co.y <= y1 and z0 <= v.co.z <= z1]
        if len(inside_v) < 80:
            return None
        excluded_boxes.append((x0, x1, y0, y1, z0, z1))

        def _kf(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            return x0 <= c.x <= x1 and y0 <= c.y <= y1 and z0 <= c.z <= z1

        obj_p, t_p = _extract_zone_object(
            master,
            out_name,
            _kf,
            bisect_planes=[(Vector((0.0, 0.0, z0)), Vector((0.0, 0.0, 1.0)))],
            cap_mat=hmats["wood_dark"],
            keep_largest_only=True,
            collection=col,
            flat_bottom_z=z0,
        )
        if t_p < 40:
            bpy.data.objects.remove(obj_p, do_unlink=True)
            return None
        # Shift pivot cleanly to resting base center for smooth Godot manipulation
        pts = [Vector(c) for c in obj_p.bound_box]
        pc = Vector((0.5 * (min(p.x for p in pts) + max(p.x for p in pts)), 0.5 * (min(p.y for p in pts) + max(p.y for p in pts)), min(p.z for p in pts)))
        for v in obj_p.data.vertices:
            v.co -= pc
        obj_p.data.update()
        obj_p.location = pc
        preserved_tris += t_p
        return obj_p

    # Carve out fused potion bottles & mortar so clean high-seg glass + stone replacements sit without duplicates
    for key in ("potion_green", "potion_blue", "potion_red", "potion_purple", "mortar_and_pestle"):
        cc = mo._cand_by_key(cands, key)
        if cc and cc.get("bounds_min_blender") and cc.get("bounds_max_blender"):
            pmin, pmax = cc["bounds_min_blender"], cc["bounds_max_blender"]
            zb = upper_z if "blue" in key or "red" in key or "purple" in key else main_z
            excluded_boxes.append((float(pmin[0]) - 0.032, float(pmax[0]) + 0.032, float(pmin[1]) - 0.032, float(pmax[1]) + 0.032, zb - 0.004, float(pmax[2]) + 0.06))

    # Extract actual original textured props where detail shines (spellbook, chest, books, candleholder, scroll)!
    extracted_map: dict[str, bpy.types.Object] = {}
    for key, label, zb in (
        ("open_spellbook", f"{asset_name}_Open_Spellbook", main_z),
        ("candleholder", f"{asset_name}_Candleholder", main_z),
        ("rolled_scroll", f"{asset_name}_Rolled_Scroll", main_z),
        ("lower_chest", f"{asset_name}_Lower_Chest", lower_z),
        ("lower_books", f"{asset_name}_Lower_Books", lower_z),
    ):
        ex = _try_extract_prop(key, label, zb)
        if ex is not None:
            extracted_map[key] = ex
            prop_objs.append(ex)

    # Drawer apron box bounds (front Y edge)
    apron_h = h * 0.115
    pocket_z_top = main_z - 0.055
    pocket_z_bot = pocket_z_top - apron_h
    pocket_z_mid = 0.5 * (pocket_z_top + pocket_z_bot)
    drw_w = w * 0.34
    drw_h = apron_h * 0.90
    drw_d = d * 0.58
    y_front = bmin.y + 0.045

    # Build crisp beveled ornate drawer fronts (forged-iron straps + sculpted brass bail pull!)
    # fused onto 5-sided hollow dark-wood drawer boxes (clean both closed AND open!)
    drawer_face_depth = 0.065
    drawer_objs: list[bpy.types.Object] = []
    drawer_boxes = [
        ("Drawer_Left", cx - drw_w - 0.03, cx - 0.03),
        ("Drawer_Right", cx + 0.03, cx + drw_w + 0.03),
    ]
    for dname, x0, x1 in drawer_boxes:
        mid_x = 0.5 * (x0 + x1)
        excluded_boxes.append((x0, x1, bmin.y - 0.06, y_front + drawer_face_depth, pocket_z_bot, pocket_z_top))

        bm_in = bmesh.new()
        wt = 0.020
        bx_w = (x1 - x0) - 0.010
        bx_h = drw_h
        # 5-sided hollow dark-wood interior box (mat 0 = wood_dark)
        mo._add_bm_box(bm_in, (0.0, drw_d * 0.50, -bx_h * 0.5 + wt * 0.5), (bx_w, drw_d, wt), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_in, (-bx_w * 0.5 + wt * 0.5, drw_d * 0.50, 0.0), (wt, drw_d, bx_h), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_in, (bx_w * 0.5 - wt * 0.5, drw_d * 0.50, 0.0), (wt, drw_d, bx_h), mat_idx=0, bevel=0.002)
        mo._add_bm_box(bm_in, (0.0, drw_d - wt * 0.5, 0.0), (bx_w, wt, bx_h), mat_idx=0, bevel=0.002)
        # Beveled harmonized oak drawer front panel + raised inner frame (mat 1 = wood)
        mo._add_bm_box(bm_in, (0.0, 0.016, 0.0), (bx_w + 0.014, 0.036, bx_h + 0.010), mat_idx=1, bevel=0.005)
        mo._add_bm_box(bm_in, (0.0, -0.004, 0.0), (bx_w * 0.84, 0.012, bx_h * 0.72), mat_idx=1, bevel=0.003)
        # Forged-iron corner straps & rivets (mat 2 = iron)
        for sx in (-1.0, 1.0):
            mo._add_bm_box(bm_in, (sx * (bx_w * 0.5 - 0.010), -0.004, 0.0), (0.028, 0.016, bx_h + 0.006), mat_idx=2, bevel=0.002)
            for sz in (-0.34, 0.34):
                mo._add_bm_cyl(bm_in, (sx * (bx_w * 0.5 - 0.010), -0.014, sz * bx_h), 0.007, 0.007, 0.008, segments=10, axis="Y", mat_idx=2)
        # Sculpted antique-brass backplate & bail pull handle (mat 3 = brass)
        mo._add_bm_box(bm_in, (0.0, -0.014, 0.0), (bx_w * 0.24, 0.008, bx_h * 0.34), mat_idx=3, bevel=0.002)
        mo._add_bm_box(bm_in, (0.0, -0.036, -0.004), (bx_w * 0.19, 0.012, 0.014), mat_idx=3, bevel=0.003)
        for sx in (-1.0, 1.0):
            mo._add_bm_box(bm_in, (sx * bx_w * 0.09, -0.024, 0.0), (0.012, 0.024, 0.016), mat_idx=3, bevel=0.002)
        _apply_planar_uv_bm(bm_in, uv_scale=1.6)
        obj_drw = _new_obj_with_custom_uv(
            f"{asset_name}_{dname}",
            bm_in,
            [hmats["wood_dark"], hmats["wood"], hmats["iron"], hmats["brass"]],
            col,
            smooth=False,
        )
        obj_drw.location = Vector((mid_x, y_front, pocket_z_mid))
        drawer_objs.append(obj_drw)

    # Now build preserved Workbench structure (original mesh minus extracted prop/drawer cutouts!)
    def _keep_bench(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()
        for x0, x1, y0, y1, z0, z1 in excluded_boxes:
            if x0 <= c.x <= x1 and y0 <= c.y <= y1 and z0 <= c.z <= z1:
                return False
        return True

    obj_struct, struct_tris = _extract_zone_object(
        master,
        f"{asset_name}_Structure",
        _keep_bench,
        bisect_planes=[
            (Vector((0.0, 0.0, main_z + 0.004)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 0.0, upper_z + 0.004)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 0.0, lower_z + 0.004)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, y_front + drawer_face_depth, 0.0)), Vector((0.0, 1.0, 0.0))),
        ],
        cap_mat=hmats["wood"],
        keep_largest_only=True,
        min_island_faces=24,
        collection=col,
    )
    preserved_tris += struct_tris
    bpy.data.objects.remove(master, do_unlink=True)

    # Attach clean harmonized wood deck repair patches over removed tabletop/shelf prop footprints
    # + dark weathered interior cavity backer behind the two sliding drawers!
    bm_patch = bmesh.new()
    # Clean main tabletop thin plank cap (eliminates ghost silhouettes under lifted bottles/book!)
    mo._add_bm_box(bm_patch, (cx, cy - 0.01, main_z + 0.002), (w * 0.90, d * 0.78, 0.008), mat_idx=0, bevel=0.002)
    # Dark-wood recessed drawer bay interior liner
    mo._add_bm_box(bm_patch, (cx, y_front + drw_d * 0.52, pocket_z_mid), (drw_w * 2.12, drw_d * 0.96, pocket_z_top - pocket_z_bot - 0.004), mat_idx=1, bevel=0.002)
    _apply_planar_uv_bm(bm_patch, uv_scale=1.2)
    obj_patch = _new_obj_with_custom_uv(f"{asset_name}_CavityPatch", bm_patch, [hmats["wood"], hmats["wood_dark"]], col, smooth=False)
    geometry_ops.deselect_all()
    obj_struct.select_set(True)
    obj_patch.select_set(True)
    bpy.context.view_layer.objects.active = obj_struct
    bpy.ops.object.join()

    # Parent drawers and extracted props cleanly to structure
    for obj_dr in drawer_objs:
        obj_dr.parent = obj_struct
        obj_dr.matrix_parent_inverse = obj_struct.matrix_world.inverted()
    for obj_p in prop_objs:
        obj_p.parent = obj_struct
        obj_p.matrix_parent_inverse = obj_struct.matrix_world.inverted()

    # Keep total triangle budget comfortably within target + 15% without losing visual detail
    cur_total = _count_tris(obj_struct) + sum(_count_tris(o) for o in drawer_objs + prop_objs)
    if cur_total > int(orig_tris * 1.12):
        ratio = max(0.75, float(orig_tris * 1.06 - sum(_count_tris(o) for o in drawer_objs + prop_objs)) / max(_count_tris(obj_struct), 1))
        if ratio < 0.98:
            mod = obj_struct.modifiers.new(name="TrimBisect", type="DECIMATE")
            mod.ratio = ratio
            geometry_ops.apply_modifier(obj_struct, mod.name)

    # High-segment blown glass + vivid colored liquid + cork potion bottles (zero color bleed!)
    pot_specs = [
        ("potion_green", f"{asset_name}_Potion_Green", (-w * 0.21, cy + 0.02, main_z + 0.006), h * 0.145, 0.068, (0.06, 0.84, 0.20), "round_flask"),
        ("potion_blue", f"{asset_name}_Potion_Blue", (-w * 0.24, cy + d * 0.18, upper_z + 0.006), h * 0.145, 0.056, (0.08, 0.36, 0.96), "tall_bottle"),
        ("potion_red", f"{asset_name}_Potion_Red", (-w * 0.14, cy + d * 0.18, upper_z + 0.006), h * 0.125, 0.058, (0.94, 0.10, 0.12), "round_flask"),
        ("potion_purple", f"{asset_name}_Potion_Purple", (-w * 0.04, cy + d * 0.18, upper_z + 0.006), h * 0.102, 0.052, (0.64, 0.14, 0.92), "squat_jar"),
    ]
    for pkey, pname, def_loc, ph, pr, lrgb, psh in pot_specs:
        cc = mo._cand_by_key(cands, pkey)
        loc = tuple(float(v) for v in cc["pivot_blender"]) if (cc and cc.get("pivot_blender")) else def_loc
        loc = (loc[0], loc[1], max(loc[2], main_z + 0.006 if "green" in pkey else upper_z + 0.006))
        prop_objs.append(_build_potion_flask(pname, loc, ph, pr, lrgb, psh, mat_cork, obj_struct, col))

    # Clean neutral carved-stone Mortar & Pestle (zero green potion contamination!)
    mp_c = mo._cand_by_key(cands, "mortar_and_pestle")
    m_loc = tuple(float(v) for v in mp_c["pivot_blender"]) if (mp_c and mp_c.get("pivot_blender")) else (-w * 0.34, cy - 0.08, main_z + 0.006)
    m_loc = (m_loc[0], m_loc[1], main_z + 0.006)
    bm_m = bmesh.new()
    mo._add_bm_lathe_z(
        bm_m,
        [(0.068, 0.0), (0.095, 0.048), (0.106, 0.115), (0.094, 0.125), (0.078, 0.115), (0.062, 0.036)],
        segments=32, mat_idx=0, cap_bottom=True, cap_top=False,
    )
    mo._add_bm_cyl(bm_m, (0.030, -0.015, 0.122), 0.018, 0.011, 0.185, segments=18, mat_idx=0, rot_euler=(0.35, 0.42, 0.0))
    _apply_planar_uv_bm(bm_m, uv_scale=2.2)
    obj_mortar = _new_obj_with_custom_uv(f"{asset_name}_Mortar_And_Pestle", bm_m, [hmats["stone"]], col, smooth=True)
    obj_mortar.location = Vector(m_loc)
    obj_mortar.parent = obj_struct
    obj_mortar.matrix_parent_inverse = obj_struct.matrix_world.inverted()
    prop_objs.append(obj_mortar)

    s_dl = mo._make_socket("drawer_left", drawer_objs[0].location, parent=obj_struct, collection=col, extras={"relationship": "linear_slide", "axis": [0, -1, 0], "max_limit": round(drw_d * 0.68, 4)})
    s_dr = mo._make_socket("drawer_right", drawer_objs[1].location, parent=obj_struct, collection=col, extras={"relationship": "linear_slide", "axis": [0, -1, 0], "max_limit": round(drw_d * 0.68, 4)})

    bpy.context.view_layer.update()
    export_objs = [obj_struct] + drawer_objs + prop_objs + [s_dl, s_dr]
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=export_objs)
    return {
        **exp,
        "reconstruction_profile": "fidelity_hybrid",
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(preserved_tris),
        "geometry_retention_pct": round(100.0 * preserved_tris / max(orig_tris, 1), 1),
        "extracted_original_props": sorted(extracted_map.keys()),
        "drawer_max_slide": round(drw_d * 0.68, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Fidelity-Preserving Fantasy Sword (Original 2K Ornate Hilt + Sharp Fullered Blade & Gem!)
# ---------------------------------------------------------------------------


def reconstruct_weapon_assembly_fidelity(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Sword",
    candidates: list[dict[str, Any]] | None = None,
    triangle_budgets: dict[str, int] | None = None,
    texture_library_dir: str = "",
    gem_variant: str = "emerald",
) -> dict[str, Any]:
    """Preserve original 2K sculpted crossguard, leather grip & pommel; crisp fullered steel blade & faceted gem."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    cands = candidates or []
    bc = mo._cand_by_key(cands, "blade") or {}
    p = bc.get("extra_params") or {}

    col = mo._make_collection(f"Forge3D_Fidelity_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = _make_harmonized_mats(tlib, f"Mat_{asset_name}")

    master, (bmin, bmax) = _import_source_glb_preserving_materials(source_glb_path)
    orig_tris = _count_tris(master)

    ax_long = int(p.get("primary_axis_index", 2))
    guard_s = float(p.get("guard_s", -0.35))
    guard_h = max(0.085, float(p.get("guard_height", 0.14)))
    blade_w = float(p.get("blade_width", 0.145))
    blade_t = float(p.get("blade_thickness", 0.042))
    s_min = float(p.get("s_min", bmin[ax_long]))
    s_max = float(p.get("s_max", bmax[ax_long]))
    pommel_len = max(0.09, float(p.get("pommel_length", 0.13)))

    # Ensure orientation: blade_dir > 0 means blade extends toward +axis; flip guard/pommel cuts cleanly if inverted
    blade_dir = float(p.get("blade_dir", 1.0))
    if blade_dir >= 0.0:
        guard_top = guard_s + guard_h * 0.55
        guard_bot = guard_s - guard_h * 0.55
        pommel_top = s_min + pommel_len
        obj_guard, t_guard = _bisect_slice_axis_obj(master, f"{asset_name}_Crossguard", ax_long, guard_bot, guard_top, hmats["iron"], collection=col, keep_largest_only=True)
        obj_grip, t_grip = _bisect_slice_axis_obj(master, f"{asset_name}_Grip", ax_long, pommel_top, guard_bot, hmats["leather"], collection=col, keep_largest_only=True)
        obj_pommel, t_pommel = _bisect_slice_axis_obj(master, f"{asset_name}_Pommel", ax_long, None, pommel_top, hmats["iron"], collection=col, keep_largest_only=True)
        grip_mid_z = 0.5 * (pommel_top + guard_bot)
        blade_len = max(0.45, s_max - guard_top + 0.03)
        blade_base_z = (guard_top - 0.02) - grip_mid_z
    else:
        guard_top = guard_s - guard_h * 0.55
        guard_bot = guard_s + guard_h * 0.55
        pommel_top = s_max - pommel_len
        obj_guard, t_guard = _bisect_slice_axis_obj(master, f"{asset_name}_Crossguard", ax_long, guard_top, guard_bot, hmats["iron"], collection=col, keep_largest_only=True)
        obj_grip, t_grip = _bisect_slice_axis_obj(master, f"{asset_name}_Grip", ax_long, guard_bot, pommel_top, hmats["leather"], collection=col, keep_largest_only=True)
        obj_pommel, t_pommel = _bisect_slice_axis_obj(master, f"{asset_name}_Pommel", ax_long, pommel_top, None, hmats["iron"], collection=col, keep_largest_only=True)
        grip_mid_z = 0.5 * (pommel_top + guard_bot)
        blade_len = max(0.45, guard_top - s_min + 0.03)
        blade_base_z = (guard_top + 0.02) - grip_mid_z
    preserved_tris = t_guard + t_grip + t_pommel
    bpy.data.objects.remove(master, do_unlink=True)

    # Assign each sword component its TRUE local pivot with identity matrix_parent_inverse!
    # Mathematically prevents ANY double-offset during parenting or glTF export.
    def _recenter_verts_to_world_pivot(ob: bpy.types.Object, pivot_z: float) -> None:
        pv = Vector((0.0, 0.0, float(pivot_z)))
        for v in ob.data.vertices:
            v.co -= pv
        ob.data.update()

    pommel_mid_z = 0.5 * (s_min + pommel_top) if blade_dir >= 0.0 else 0.5 * (pommel_top + s_max)
    _recenter_verts_to_world_pivot(obj_grip, grip_mid_z)
    _recenter_verts_to_world_pivot(obj_guard, guard_s)
    _recenter_verts_to_world_pivot(obj_pommel, pommel_mid_z)

    obj_grip.location = Vector((0.0, 0.0, grip_mid_z))
    obj_grip.matrix_parent_inverse = Matrix.Identity(4)

    # Build crisp straight fullered double-edged diamond-section blade with razor tip!
    bm_bl = bmesh.new()
    uv_bl = bm_bl.loops.layers.uv.verify()
    stations = [
        (0.00, blade_w * 0.50, blade_t * 0.44, blade_w * 0.14),
        (0.18, blade_w * 0.47, blade_t * 0.40, blade_w * 0.13),
        (0.55, blade_w * 0.41, blade_t * 0.34, blade_w * 0.10),
        (0.80, blade_w * 0.31, blade_t * 0.25, blade_w * 0.06),
        (0.92, blade_w * 0.17, blade_t * 0.16, 0.004),
    ]
    b_rings = []
    for t_s, hw, ht, fh in stations:
        zz = t_s * blade_len
        pts = [
            (-hw, 0.0, zz),
            (-fh, ht * 0.92, zz),
            (0.0, ht * 0.55, zz),  # central fuller groove!
            (fh, ht * 0.92, zz),
            (hw, 0.0, zz),
            (fh, -ht * 0.92, zz),
            (0.0, -ht * 0.55, zz),
            (-fh, -ht * 0.92, zz),
        ]
        b_rings.append([bm_bl.verts.new(pt) for pt in pts])
    for si in range(len(b_rings) - 1):
        r0, r1 = b_rings[si], b_rings[si + 1]
        v0, v1 = stations[si][0] * 1.4, stations[si + 1][0] * 1.4
        for k in range(8):
            k2 = (k + 1) % 8
            f = bm_bl.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
            f.material_index = 0
            f.loops[0][uv_bl].uv = (k / 8.0, v0)
            f.loops[1][uv_bl].uv = ((k + 1) / 8.0, v0)
            f.loops[2][uv_bl].uv = ((k + 1) / 8.0, v1)
            f.loops[3][uv_bl].uv = (k / 8.0, v1)
    tip = bm_bl.verts.new((0.0, 0.0, blade_len))
    for k in range(8):
        k2 = (k + 1) % 8
        f = bm_bl.faces.new((b_rings[-1][k], b_rings[-1][k2], tip))
        f.material_index = 0
        f.loops[0][uv_bl].uv = (k / 8.0, 1.28)
        f.loops[1][uv_bl].uv = ((k + 1) / 8.0, 1.28)
        f.loops[2][uv_bl].uv = ((k + 0.5) / 8.0, 1.45)
    bm_bl.faces.new(list(reversed(b_rings[0]))).material_index = 0
    obj_blade = _new_obj_with_custom_uv(f"{asset_name}_Blade", bm_bl, [hmats["steel"]], col, smooth=False)

    # Independent proud faceted Gemstone (supports Emerald / Ruby / Sapphire swap!)
    gem_colors = {
        "emerald": (0.08, 0.78, 0.34),
        "ruby": (0.86, 0.10, 0.16),
        "sapphire": (0.12, 0.34, 0.88),
        "amethyst": (0.58, 0.18, 0.84),
    }
    g_rgb = gem_colors.get(gem_variant.lower(), gem_colors["emerald"])
    mat_gem = mo._make_pbr_mat(
        f"Mat_Gemstone_{gem_variant.title()}", g_rgb,
        roughness=0.05, metallic=0.0, ior=1.64, coat=0.90, specular=0.96,
        emission_rgb=g_rgb, emission_strength=0.35,
    )
    bm_g = bmesh.new()
    # Dual front/back proud faceted lozenge stone seated right on crossguard center
    g_depth = max(abs(v.co.y) for v in obj_guard.data.vertices) if obj_guard.data.vertices else blade_t * 1.1
    bmesh.ops.create_icosphere(bm_g, subdivisions=1, radius=0.036, matrix=Matrix.Diagonal((0.88, g_depth * 1.18 / 0.036, 1.12, 1.0)))
    _apply_planar_uv_bm(bm_g, uv_scale=2.0)
    obj_gem = _new_obj_with_custom_uv(f"{asset_name}_Gemstone", bm_g, [mat_gem], col, smooth=False)

    # Explicit local offsets relative to parent pivot with Identity matrix_parent_inverse!
    obj_guard.parent = obj_grip
    obj_guard.matrix_parent_inverse = Matrix.Identity(4)
    obj_guard.location = Vector((0.0, 0.0, guard_s - grip_mid_z))

    obj_pommel.parent = obj_grip
    obj_pommel.matrix_parent_inverse = Matrix.Identity(4)
    obj_pommel.location = Vector((0.0, 0.0, pommel_mid_z - grip_mid_z))

    obj_blade.parent = obj_guard
    obj_blade.matrix_parent_inverse = Matrix.Identity(4)
    obj_blade.location = Vector((0.0, 0.0, (guard_top - 0.02) - guard_s))

    obj_gem.parent = obj_guard
    obj_gem.matrix_parent_inverse = Matrix.Identity(4)
    obj_gem.location = Vector((0.0, 0.0, 0.0))

    s_eq = mo._make_socket("equipment_grip", (0.0, 0.0, 0.0), parent=obj_grip, collection=col, extras={"relationship": "equipment_attachment", "purpose": "hand_grip"})
    s_eq.matrix_parent_inverse = Matrix.Identity(4)
    s_eq.location = Vector((0.0, 0.0, 0.0))
    bpy.context.view_layer.update()
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=[obj_grip, obj_guard, obj_pommel, obj_blade, obj_gem, s_eq])
    return {
        **exp,
        "reconstruction_profile": "fidelity_hybrid",
        "gem_variant": gem_variant,
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(preserved_tris),
        "geometry_retention_pct": round(100.0 * preserved_tris / max(orig_tris, 1), 1),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Library Reuse Secondary Hand-Truck with Harmonized 2K Materials!
# ---------------------------------------------------------------------------


def build_reused_wheel_secondary_fidelity(
    wheel_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Secondary_Rack_Cart",
    wheel_scale: float = 0.85,
    texture_library_dir: str = "",
) -> dict[str, Any]:
    """Build secondary 2-wheel hand-truck reusing saved fidelity 2K wheel GLB (zero AI pass!)."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    col = mo._make_collection(f"Forge3D_Reuse_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    hmats = _make_harmonized_mats(tlib, f"Mat_{asset_name}")

    geometry_ops.purge_stale_gltf_node_groups()
    geometry_ops.import_model(str(Path(wheel_glb_path).resolve()), merge_vertices=True, import_shading="NORMALS")
    imported = geometry_ops.get_mesh_objects()
    if not imported:
        raise ValueError(f"Library wheel GLB contained no mesh: {wheel_glb_path}")
    # Join multi-material primitives of imported wheel cleanly if split by glTF
    geometry_ops.deselect_all()
    for o in imported:
        o.select_set(True)
    bpy.context.view_layer.objects.active = imported[0]
    if len(imported) > 1:
        bpy.ops.object.join()
    wheel_obj_tmp = bpy.context.view_layer.objects.active
    wheel_mesh = wheel_obj_tmp.data
    bpy.data.objects.remove(wheel_obj_tmp, do_unlink=True)

    mn_x = min(v.co.x for v in wheel_mesh.vertices) * wheel_scale
    mx_x = max(v.co.x for v in wheel_mesh.vertices) * wheel_scale
    mn_z = min(v.co.z for v in wheel_mesh.vertices) * wheel_scale
    mx_z = max(v.co.z for v in wheel_mesh.vertices) * wheel_scale
    w_thick = mx_x - mn_x
    w_rad = 0.5 * (mx_z - mn_z)
    half_frame = 0.34
    wheel_cx = half_frame + w_thick * 0.5 + 0.045

    bm_fr = bmesh.new()
    for sx in (-1.0, 1.0):
        mo._add_bm_box(bm_fr, (sx * (half_frame - 0.03), 0.0, w_rad + 0.46), (0.06, 0.06, 0.96), mat_idx=0, bevel=0.006)
    for cz in (w_rad + 0.14, w_rad + 0.42, w_rad + 0.72, w_rad + 0.94):
        mo._add_bm_box(bm_fr, (0.0, 0.0, cz), (half_frame * 2.0, 0.052, 0.062), mat_idx=1, bevel=0.005)
    mo._add_bm_box(bm_fr, (0.0, -0.22, w_rad * 0.45), (half_frame * 1.92, 0.42, 0.032), mat_idx=0, bevel=0.005)
    _apply_planar_uv_bm(bm_fr, uv_scale=1.5)
    obj_fr = _new_obj_with_custom_uv(f"{asset_name}_Frame", bm_fr, [hmats["iron"], hmats["wood"]], col, smooth=False)

    bm_ax = bmesh.new()
    mo._add_bm_cyl(bm_ax, (0.0, 0.0, 0.0), 0.028, 0.028, (wheel_cx + w_thick * 0.60) * 2.0, segments=24, axis="X", mat_idx=0)
    _apply_planar_uv_bm(bm_ax, uv_scale=1.5)
    obj_ax = _new_obj_with_custom_uv(f"{asset_name}_Axle", bm_ax, [hmats["iron"]], col, smooth=True)
    obj_ax.location = Vector((0.0, 0.0, w_rad))
    obj_ax.parent = obj_fr
    obj_ax.matrix_parent_inverse = obj_fr.matrix_world.inverted()

    obj_wl = bpy.data.objects.new(f"{asset_name}_Reused_Wheel_Left", wheel_mesh)
    obj_wl.scale = Vector((wheel_scale, wheel_scale, wheel_scale))
    obj_wl.location = Vector((wheel_cx, 0.0, w_rad))
    col.objects.link(obj_wl)
    obj_wl.parent = obj_fr
    obj_wl.matrix_parent_inverse = obj_fr.matrix_world.inverted()

    obj_wr = bpy.data.objects.new(f"{asset_name}_Reused_Wheel_Right", wheel_mesh)
    obj_wr.scale = Vector((wheel_scale, wheel_scale, wheel_scale))
    obj_wr.location = Vector((-wheel_cx, 0.0, w_rad))
    col.objects.link(obj_wr)
    obj_wr.parent = obj_fr
    obj_wr.matrix_parent_inverse = obj_fr.matrix_world.inverted()

    s_l = mo._make_socket("wheel_left", (wheel_cx, 0.0, w_rad), parent=obj_fr, collection=col, extras={"relationship": "rotational_axle", "source": "component_library"})
    s_r = mo._make_socket("wheel_right", (-wheel_cx, 0.0, w_rad), parent=obj_fr, collection=col, extras={"relationship": "rotational_axle", "source": "component_library"})

    bpy.context.view_layer.update()
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=[obj_fr, obj_ax, obj_wl, obj_wr, s_l, s_r])
    return {
        **exp,
        "reused_wheel_glb": str(Path(wheel_glb_path).resolve()),
        "wheel_scale": wheel_scale,
        "wheel_radius": round(w_rad, 5),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
