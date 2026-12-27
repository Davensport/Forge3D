"""Milestone 4.5B Blender 5.2 universal component preparation, fitting, Mode 1 rigid socket
assembly, Mode 2 localized collar-band seam integration, and modular Godot GLB export.

STRICT RULE: Must import ONLY Python stdlib, bpy, bmesh, and mathutils (zero third-party pip packages).
Never globally voxel-remeshes, smooths, or decimates high-detail assets during seam integration.
Never silently classifies skipped safety checks as 'passed' — uses explicit 'unverified'.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_ray_tri

from .component_ops import (
    _audit_connected_components_bm,
    _bisect_subset_faces,
    _export_single_object_glb,
    _extract_aabb_list,
    _make_flat_mat,
    _measure_boundary_loops_bm,
    _normalize_vec,
    _point_in_any_box,
)
from .deform_ops import _quantized_key
from .geometry_ops import ensure_object_mode, get_collection_fingerprint, import_model
from .repair_ops import _world_aabb


def _import_glb_as_single_mesh(path: str, name: str, collection: bpy.types.Collection | None = None) -> bpy.types.Object:
    """Import a GLB cleanly, joining multi-primitive imports into one mesh object under collection."""
    before = set(bpy.data.objects)
    import_model(path, merge_vertices=False, import_shading="NORMALS")
    after = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not after:
        raise ValueError(f"No mesh objects imported from {path}")
    ensure_object_mode()
    if len(after) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in after:
            o.select_set(True)
        bpy.context.view_layer.objects.active = after[0]
        bpy.ops.object.join()
        obj = after[0]
    else:
        obj = after[0]
    obj.name = name
    if collection is not None:
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        collection.objects.link(obj)
    return obj


def _build_transform_matrix(xf: dict[str, Any] | None) -> Matrix:
    if not xf:
        return Matrix.Identity(4)
    pos = xf.get("position") or [0.0, 0.0, 0.0]
    quat = xf.get("rotation_xyzw") or [0.0, 0.0, 0.0, 1.0]
    scl = xf.get("scale") or [1.0, 1.0, 1.0]
    q = Quaternion((float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2])))
    q.normalize()
    loc_m = Matrix.Translation(Vector((float(pos[0]), float(pos[1]), float(pos[2]))))
    rot_m = q.to_matrix().to_4x4()
    scl_m = Matrix.Diagonal(Vector((float(scl[0]), float(scl[1]), float(scl[2]), 1.0)))
    return loc_m @ rot_m @ scl_m


def _decompose_matrix_to_transform3d(mat: Matrix) -> dict[str, Any]:
    loc, rot_q, scl = mat.decompose()
    rot_q.normalize()
    return {
        "position": [round(float(loc.x), 6), round(float(loc.y), 6), round(float(loc.z), 6)],
        "rotation_xyzw": [round(float(rot_q.x), 6), round(float(rot_q.y), 6), round(float(rot_q.z), 6), round(float(rot_q.w), 6)],
        "scale": [round(float(scl.x), 6), round(float(scl.y), 6), round(float(scl.z), 6)],
        "coord_frame": "blender_z_up",
    }


def _apply_object_transform_to_mesh(obj: bpy.types.Object, mat_world: Matrix) -> None:
    """Bake a world transform directly into mesh vertices and reset object matrix to identity."""
    obj.data.transform(mat_world)
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()


def _extract_ordered_boundary_loops(bm: bmesh.types.BMesh, mw: Matrix) -> list[list[bmesh.types.BMVert]]:
    """Walk open boundary edges (len(link_faces)==1) into ordered cyclic vertex lists."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bd_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if not bd_edges:
        return []
    adj: dict[int, list[int]] = {}
    for e in bd_edges:
        a, b = e.verts[0].index, e.verts[1].index
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    visited: set[int] = set()
    loops: list[list[bmesh.types.BMVert]] = []
    for start in list(adj.keys()):
        if start in visited:
            continue
        ring: list[int] = [start]
        visited.add(start)
        cur = start
        while True:
            nbs = [n for n in adj.get(cur, ()) if n not in visited]
            if not nbs:
                break
            nxt = nbs[0]
            visited.add(nxt)
            ring.append(nxt)
            cur = nxt
        if len(ring) >= 3:
            loops.append([bm.verts[i] for i in ring])
    loops.sort(key=len, reverse=True)
    return loops


def _loop_centroid(loop: list[bmesh.types.BMVert]) -> Vector:
    if not loop:
        return Vector((0.0, 0.0, 0.0))
    return sum((v.co for v in loop), Vector((0.0, 0.0, 0.0))) / len(loop)


def _loop_orientation_sign(loop: list[bmesh.types.BMVert], center: Vector, normal: Vector) -> float:
    acc = 0.0
    n = len(loop)
    for i in range(n):
        a = loop[i].co - center
        b = loop[(i + 1) % n].co - center
        acc += a.cross(b).dot(normal)
    return 1.0 if acc >= 0.0 else -1.0


def _delete_non_primary_micro_specks(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    scene_diag: float,
    protected_component_indices: set[int],
) -> tuple[int, int]:
    """Delete ONLY verified micro-speck islands, strictly preserving primary & inspect_detail islands."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()
    if len(bm.faces) == 0:
        return 0, 0
    eps = max(1e-6, scene_diag * 1e-5)
    parent = list(range(len(bm.verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_first: dict[tuple[int, int, int], int] = {}
    for v in bm.verts:
        k = _quantized_key(v.co, eps)
        prev = key_first.get(k)
        if prev is None:
            key_first[k] = v.index
        else:
            union(prev, v.index)
    for f in bm.faces:
        v0 = f.verts[0].index
        for v in f.verts[1:]:
            union(v0, v.index)

    comp_faces: dict[int, list[bmesh.types.BMFace]] = {}
    comp_area: dict[int, float] = {}
    comp_bounds: dict[int, tuple[list[float], list[float]]] = {}
    total_area = 0.0
    total_faces = len(bm.faces)
    for f in bm.faces:
        r = find(f.verts[0].index)
        comp_faces.setdefault(r, []).append(f)
        ar = float(f.calc_area())
        total_area += ar
        comp_area[r] = comp_area.get(r, 0.0) + ar
        wc = mw @ f.calc_center_median()
        if r not in comp_bounds:
            comp_bounds[r] = ([wc.x, wc.y, wc.z], [wc.x, wc.y, wc.z])
        else:
            mn, mx = comp_bounds[r]
            mn[0] = min(mn[0], wc.x)
            mn[1] = min(mn[1], wc.y)
            mn[2] = min(mn[2], wc.z)
            mx[0] = max(mx[0], wc.x)
            mx[1] = max(mx[1], wc.y)
            mx[2] = max(mx[2], wc.z)

    ordered = sorted(comp_faces.keys(), key=lambda r: (-len(comp_faces[r]), -comp_area[r]))
    total_area = max(total_area, 1e-12)
    diag = max(scene_diag, 1e-6)
    to_del_faces: list[bmesh.types.BMFace] = []
    removed_islands = 0
    for idx, r in enumerate(ordered):
        if idx == 0 or idx in protected_component_indices:
            continue
        fc = len(comp_faces[r])
        area_ratio = comp_area[r] / total_area
        face_ratio = fc / max(1, total_faces)
        mn, mx = comp_bounds[r]
        span_ratio = math.sqrt((mx[0] - mn[0]) ** 2 + (mx[1] - mn[1]) ** 2 + (mx[2] - mn[2]) ** 2) / diag
        if area_ratio < 0.0005 and face_ratio < 0.002 and span_ratio < 0.03:
            to_del_faces.extend(comp_faces[r])
            removed_islands += 1

    if to_del_faces:
        bmesh.ops.delete(bm, geom=to_del_faces, context="FACES")
        orph = [v for v in bm.verts if len(v.link_faces) == 0]
        if orph:
            bmesh.ops.delete(bm, geom=orph, context="VERTS")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
    return removed_islands, len(to_del_faces)


def _analyze_axial_profile_bm(
    bm: bmesh.types.BMesh,
    axis_dir: Vector | None = None,
    num_slices: int = 28,
) -> dict[str, Any]:
    """Universal cross-section profile analyzer along axis_dir (works for any organic shape).

    Measures per-slice spans, median equivalent radius (robust to micro-specks), aspect ratio,
    centroid, and axial radial gradient dR/dz. Detects flared pedestals or flat base end-caps
    in the bottom 25% without assuming circularity (limbs, heads, tails, wings, branches).
    """
    ax = (axis_dir.normalized() if (axis_dir is not None and axis_dir.length > 1e-6) else Vector((0.0, 0.0, 1.0)))
    ref = Vector((1.0, 0.0, 0.0)) if abs(ax.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = ax.cross(ref).normalized()
    v_ax = ax.cross(u).normalized()

    pts = [v.co for v in bm.verts if v.is_valid]
    if len(pts) < 16:
        return {
            "detected_pedestal": False,
            "recommended_clip_z": None,
            "slice_count": 0,
            "slices": [],
            "axis_dir": [round(float(c), 5) for c in ax],
        }

    s_vals = [p.dot(ax) for p in pts]
    s_min, s_max = min(s_vals), max(s_vals)
    span = max(1e-6, s_max - s_min)
    n_sl = max(8, min(64, int(num_slices)))
    bins: list[list[Vector]] = [[] for _ in range(n_sl)]
    for p, sv in zip(pts, s_vals):
        bi = int((sv - s_min) / span * (n_sl - 1))
        bi = max(0, min(n_sl - 1, bi))
        bins[bi].append(p)

    slices: list[dict[str, Any]] = []
    for bi, bpts in enumerate(bins):
        z_lo = s_min + span * (bi / n_sl)
        z_hi = s_min + span * ((bi + 1) / n_sl)
        z_mid = 0.5 * (z_lo + z_hi)
        if len(bpts) < 3:
            slices.append({
                "index": bi, "z_min": round(z_lo, 5), "z_max": round(z_hi, 5),
                "z_mid": round(z_mid, 5), "z_pct": round((bi + 0.5) / n_sl * 100.0, 1),
                "count": len(bpts), "x_span": 0.0, "y_span": 0.0,
                "r_med": 0.0, "aspect_ratio": 1.0, "cx": 0.0, "cy": 0.0, "dR_dz": 0.0,
            })
            continue
        us = [p.dot(u) for p in bpts]
        vs = [p.dot(v_ax) for p in bpts]
        cx = float(statistics.median(us))
        cy = float(statistics.median(vs))
        rads = [math.hypot(px - cx, py - cy) for px, py in zip(us, vs)]
        r_med = float(statistics.median(rads))
        x_sp = max(us) - min(us)
        y_sp = max(vs) - min(vs)
        mn_sp = max(1e-6, min(x_sp, y_sp))
        ar = max(x_sp, y_sp) / mn_sp
        slices.append({
            "index": bi, "z_min": round(z_lo, 5), "z_max": round(z_hi, 5),
            "z_mid": round(z_mid, 5), "z_pct": round((bi + 0.5) / n_sl * 100.0, 1),
            "count": len(bpts), "x_span": round(x_sp, 5), "y_span": round(y_sp, 5),
            "r_med": round(r_med, 5), "aspect_ratio": round(ar, 3),
            "cx": round(cx, 5), "cy": round(cy, 5), "dR_dz": 0.0,
        })

    # Compute finite-difference axial radial gradient dR/dz
    for i in range(n_sl):
        if slices[i]["count"] < 3:
            continue
        i0 = max(0, i - 1)
        i1 = min(n_sl - 1, i + 1)
        dz = slices[i1]["z_mid"] - slices[i0]["z_mid"]
        if dz > 1e-6 and slices[i0]["count"] >= 3 and slices[i1]["count"] >= 3:
            slices[i]["dR_dz"] = round((slices[i1]["r_med"] - slices[i0]["r_med"]) / dz, 4)

    non_empty_counts = [s["count"] for s in slices if s["count"] >= 3]
    med_cnt = float(statistics.median(non_empty_counts)) if non_empty_counts else 1.0
    bottom = [s for s in slices if s["z_pct"] <= 25.0 and s["count"] >= 3]
    neck_band = [s for s in slices if 10.0 <= s["z_pct"] <= 48.0 and s["count"] >= 3]

    detected_pedestal = False
    recommended_clip_z: float | None = None
    if bottom and neck_band:
        min_neck = min(neck_band, key=lambda s: s["r_med"])
        min_r = max(1e-6, min_neck["r_med"])
        bot_r_max = max(s["r_med"] for s in bottom if s["z_mid"] <= min_neck["z_mid"]) if any(s["z_mid"] <= min_neck["z_mid"] for s in bottom) else 0.0
        bot_cnt_max = max(s["count"] for s in bottom[:max(1, len(bottom) // 2)])
        is_flare = bot_r_max > min_r * 1.15
        is_flat_cap = bot_cnt_max > med_cnt * 2.5
        if is_flare or is_flat_cap:
            detected_pedestal = True
            # Place recommended clip cleanly above the end-cap/flare zone in the stable neck band
            flare_end_idx = 0
            for s in bottom:
                if s["r_med"] > min_r * 1.12 or s["count"] > med_cnt * 2.2:
                    flare_end_idx = max(flare_end_idx, s["index"])
            pick_idx = min(n_sl - 1, max(flare_end_idx + 1, min_neck["index"]))
            # Ensure we stay clear above the very bottom flat cap (at least ~7% up the mesh)
            min_safe_z = s_min + span * 0.07
            recommended_clip_z = round(max(min_safe_z, float(slices[pick_idx]["z_mid"])), 5)

    return {
        "detected_pedestal": detected_pedestal,
        "recommended_clip_z": recommended_clip_z,
        "slice_count": len(slices),
        "median_slice_count": round(med_cnt, 1),
        "axis_dir": [round(float(c), 5) for c in ax],
        "s_min": round(float(s_min), 5),
        "s_max": round(float(s_max), 5),
        "slices": slices,
    }


def _find_live_loop_nearest(bm: bmesh.types.BMesh, centroid_hint: Vector) -> list[bmesh.types.BMVert]:
    """Re-extract open boundary loops from live BMesh and return the one nearest centroid_hint."""
    all_loops = _extract_ordered_boundary_loops(bm, Matrix.Identity(4))
    if not all_loops:
        return []
    cand_loops = [lp for lp in all_loops if len(lp) >= 8]
    if not cand_loops:
        cand_loops = all_loops
    return min(cand_loops, key=lambda lp: (_loop_centroid(lp) - centroid_hint).length_squared)


def _analyze_boundary_compatibility(
    coords_a: list[Vector],
    coords_b: list[Vector],
    c_a: Vector,
    c_b: Vector,
    n_hint: Vector,
) -> dict[str, Any]:
    """Compute host vs candidate boundary compatibility metrics in the plane perpendicular to n_hint."""
    ax = n_hint.normalized() if n_hint.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(ax.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = ax.cross(ref).normalized()
    v_ax = ax.cross(u).normalized()

    def _stats(coords: list[Vector], ctr: Vector) -> tuple[float, float, float]:
        if not coords:
            return 0.0, 0.0, 1.0
        us = [(p - ctr).dot(u) for p in coords]
        vs = [(p - ctr).dot(v_ax) for p in coords]
        rads = [math.hypot(px, py) for px, py in zip(us, vs)]
        r_mean = float(statistics.fmean(rads))
        r_med = float(statistics.median(rads))
        # 2D covariance eigenvalues for rotation-invariant aspect ratio
        n = max(1, len(us))
        mu = sum(us) / n
        mv = sum(vs) / n
        cxx = sum((x - mu) ** 2 for x in us) / n
        cyy = sum((y - mv) ** 2 for y in vs) / n
        cxy = sum((x - mu) * (y - mv) for x, y in zip(us, vs)) / n
        tr = cxx + cyy
        disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
        l1 = max(1e-12, 0.5 * (tr + disc))
        l2 = max(1e-12, 0.5 * (tr - disc))
        return r_mean, r_med, math.sqrt(l1 / l2)

    ra_mean, ra_med, ar_a = _stats(coords_a, c_a)
    rb_mean, rb_med, ar_b = _stats(coords_b, c_b)
    disp = c_b - c_a
    dz = float(disp.dot(ax))
    lat_off = (disp - ax * dz).length
    iface_diam = max(1e-6, 2.0 * max(ra_med, rb_med))
    rad_mismatch = max(ra_med, rb_med) / max(1e-6, min(ra_med, rb_med)) if (ra_med > 1e-6 and rb_med > 1e-6) else 1.0
    slope = dz / max(1e-5, abs(rb_med - ra_med))
    return {
        "host_radius_mean": round(ra_mean, 5),
        "host_radius_median": round(ra_med, 5),
        "host_aspect_ratio": round(ar_a, 3),
        "cand_radius_mean": round(rb_mean, 5),
        "cand_radius_median": round(rb_med, 5),
        "cand_aspect_ratio": round(ar_b, 3),
        "radial_mismatch_ratio": round(rad_mismatch, 3),
        "lateral_offset_frac": round(lat_off / iface_diam, 4),
        "axial_gap": round(dz, 5),
        "axial_to_radial_slope": round(slope, 3),
    }


def prepare_component_candidate(
    input_glb_path: str,
    output_glb_path: str,
    prep_spec: dict[str, Any] | None = None,
    export_normals: bool = False,
) -> dict[str, Any]:
    """Non-destructively prepare a candidate mesh (pedestal clip, band trim, micro-speck cleanup)."""
    ensure_object_mode()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    spec = dict(prep_spec or {})
    obj = _import_glb_as_single_mesh(input_glb_path, "CandidatePrep")
    _apply_object_transform_to_mesh(obj, obj.matrix_world.copy())
    bmin, bmax = _world_aabb(obj)
    scene_diag = max(1e-5, (bmax - bmin).length)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before_v = len(bm.verts)
    before_f = len(bm.faces)
    before_audit = _audit_connected_components_bm(bm, Matrix.Identity(4), scene_diag, max_entries=30)

    # 0. Universal axial cross-section analysis (pedestal/flare/end-cap detection)
    clip_no_hint = _normalize_vec(spec.get("clip_plane_normal"), (0.0, 0.0, 1.0)) if spec.get("clip_plane_normal") else Vector((0.0, 0.0, 1.0))
    profile_analysis = _analyze_axial_profile_bm(bm, axis_dir=clip_no_hint, num_slices=28)

    # 1. Optional oriented plane clip (explicit OR auto-detected pedestal clip)
    eff_clip_origin = spec.get("clip_plane_origin")
    eff_clip_normal = spec.get("clip_plane_normal")
    if (not eff_clip_origin) and bool(spec.get("auto_detect_pedestal_clip", False)):
        if profile_analysis.get("detected_pedestal") and profile_analysis.get("recommended_clip_z") is not None:
            rec_z = float(profile_analysis["recommended_clip_z"])
            eff_clip_origin = [round(float(clip_no_hint.x * rec_z), 5), round(float(clip_no_hint.y * rec_z), 5), round(float(clip_no_hint.z * rec_z), 5)]
            eff_clip_normal = [float(clip_no_hint.x), float(clip_no_hint.y), float(clip_no_hint.z)]

    if eff_clip_origin and eff_clip_normal:
        p_co = Vector(tuple(float(x) for x in eff_clip_origin))
        p_no = _normalize_vec(eff_clip_normal, (0.0, 0.0, 1.0))
        _bisect_subset_faces(bm, Matrix.Identity(4), p_co, p_no, [])
        del_faces = [f for f in bm.faces if (f.calc_center_median() - p_co).dot(p_no) < 0.0]
        if del_faces and len(del_faces) < len(bm.faces):
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            orph = [v for v in bm.verts if len(v.link_faces) == 0]
            if orph:
                bmesh.ops.delete(bm, geom=orph, context="VERTS")
        # Keep primary island near upper side if bisect disconnected scraps
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    # 2. Optional oriented box keep-filter (e.g., trim side metal strips from chest lock)
    if spec.get("clip_box_center") and spec.get("clip_box_extents"):
        ctr = Vector(tuple(float(x) for x in spec["clip_box_center"]))
        hx, hy, hz = [max(0.005, float(e) * 0.5) for e in spec["clip_box_extents"]]
        eul = spec.get("clip_box_rotation_euler_deg") or [0.0, 0.0, 0.0]
        rot = Euler((math.radians(float(eul[0])), math.radians(float(eul[1])), math.radians(float(eul[2]))), "XYZ").to_matrix()
        rot_inv = rot.inverted_safe()
        for axis, hlen in (
            (rot @ Vector((1.0, 0.0, 0.0)), hx),
            (rot @ Vector((0.0, 1.0, 0.0)), hy),
            (rot @ Vector((0.0, 0.0, 1.0)), hz),
        ):
            for sgn in (-1.0, 1.0):
                _bisect_subset_faces(bm, Matrix.Identity(4), ctr + axis * (sgn * hlen), axis * sgn, [])
        del_faces = []
        for f in bm.faces:
            lp = rot_inv @ (f.calc_center_median() - ctr)
            if not (abs(lp.x) <= hx + 1e-5 and abs(lp.y) <= hy + 1e-5 and abs(lp.z) <= hz + 1e-5):
                del_faces.append(f)
        if del_faces and len(del_faces) < len(bm.faces):
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
            orph = [v for v in bm.verts if len(v.link_faces) == 0]
            if orph:
                bmesh.ops.delete(bm, geom=orph, context="VERTS")
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

    # 3. Conservative micro-speck removal (strictly protects inspect_detail islands!)
    removed_islands = 0
    removed_speck_faces = 0
    if bool(spec.get("remove_micro_specks_only", True)):
        prot_idx = {int(i) for i in (spec.get("protected_component_indices") or [])}
        removed_islands, removed_speck_faces = _delete_non_primary_micro_specks(
            bm, Matrix.Identity(4), scene_diag, prot_idx
        )

    # 4. Safe degenerate cleanup
    degen_removed = 0
    if bool(spec.get("clean_degenerates", True)):
        res_deg = bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=list(bm.edges))
        degen_removed = int(len(res_deg.get("region", [])) if isinstance(res_deg, dict) else 0)

    bm.normal_update()
    bm.to_mesh(obj.data)
    obj.data.update()
    after_v = len(bm.verts)
    after_f = len(bm.faces)
    after_audit = _audit_connected_components_bm(bm, Matrix.Identity(4), scene_diag, max_entries=30)
    boundary = _measure_boundary_loops_bm(bm, Matrix.Identity(4))
    bm.free()

    _export_single_object_glb(obj, output_glb_path, export_normals=export_normals)
    return {
        "output_glb_path": str(Path(output_glb_path).resolve()),
        "before_vertex_count": before_v,
        "before_face_count": before_f,
        "after_vertex_count": after_v,
        "after_face_count": after_f,
        "removed_micro_speck_islands": removed_islands,
        "removed_micro_speck_faces": removed_speck_faces,
        "degenerates_dissolved": degen_removed,
        "boundary_metrics": boundary,
        "before_component_count": len(before_audit),
        "after_component_count": len(after_audit),
        "after_floating_audit": after_audit,
        "profile_analysis": {
            "detected_pedestal": profile_analysis.get("detected_pedestal", False),
            "recommended_clip_z": profile_analysis.get("recommended_clip_z"),
            "slice_count": profile_analysis.get("slice_count", 0),
            "auto_clip_applied": bool(
                (not spec.get("clip_plane_origin"))
                and spec.get("auto_detect_pedestal_clip", False)
                and eff_clip_origin is not None
            ),
            "applied_clip_origin": [round(float(x), 5) for x in eff_clip_origin] if eff_clip_origin else None,
        },
    }


def _bvh_overlap_and_gap_stats(
    host_obj: bpy.types.Object,
    cand_obj: bpy.types.Object,
    max_samples: int = 1200,
) -> dict[str, Any]:
    """Fast localized BVHTree overlap and surface-gap measurement between two objects."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    host_bvh = BVHTree.FromObject(host_obj, depsgraph)
    cand_bvh = BVHTree.FromObject(cand_obj, depsgraph)
    overlaps = host_bvh.overlap(cand_bvh)

    cand_verts = cand_obj.data.vertices
    step = max(1, len(cand_verts) // max_samples)
    dists: list[float] = []
    mw_c = cand_obj.matrix_world
    mw_h_inv = host_obj.matrix_world.inverted_safe()
    for i in range(0, len(cand_verts), step):
        wp = mw_c @ cand_verts[i].co
        loc_p = mw_h_inv @ wp
        hit_loc, _hit_n, _hit_idx, dist = host_bvh.find_nearest(loc_p)
        if hit_loc is not None and dist is not None:
            dists.append(float(dist))

    gap_min = min(dists) if dists else 0.0
    gap_mean = statistics.fmean(dists) if dists else 0.0
    gap_max = max(dists) if dists else 0.0
    return {
        "overlap_pair_count": len(overlaps),
        "collision_detected": len(overlaps) > 0,
        "sample_count": len(dists),
        "distance_min": round(gap_min, 5),
        "distance_mean": round(gap_mean, 5),
        "distance_max": round(gap_max, 5),
    }


def fit_component_to_socket(
    host_glb_path: str,
    candidate_glb_path: str,
    socket_origin_blender: list[float],
    socket_normal_blender: list[float],
    *,
    host_interface_diameter: float = 0.0,
    fit_spec: dict[str, Any] | None = None,
    explicit_transform: dict[str, Any] | None = None,
    original_extracted_glb_path: str = "",
    fitted_preview_glb_path: str = "",
    export_normals: bool = False,
) -> dict[str, Any]:
    """Compute/apply universal fitting, common-coord boundary metrics & BVHTree clearance preview."""
    ensure_object_mode()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    host_obj = _import_glb_as_single_mesh(host_glb_path, "Host_Base")
    cand_obj = _import_glb_as_single_mesh(candidate_glb_path, "Candidate_Fitted")
    _apply_object_transform_to_mesh(host_obj, host_obj.matrix_world.copy())
    _apply_object_transform_to_mesh(cand_obj, cand_obj.matrix_world.copy())

    sock_pos = Vector(tuple(float(x) for x in socket_origin_blender))
    sock_norm = _normalize_vec(socket_normal_blender, (0.0, 0.0, 1.0))

    bm_c = bmesh.new()
    bm_c.from_mesh(cand_obj.data)
    c_bd_local = _measure_boundary_loops_bm(bm_c, Matrix.Identity(4))
    bm_c.free()
    c_min, c_max = _world_aabb(cand_obj)
    c_center = (c_min + c_max) * 0.5
    if c_bd_local["boundary_edge_count"] > 0:
        cand_anchor = Vector(tuple(c_bd_local["interface_centroid_blender"]))
        cand_norm = _normalize_vec(c_bd_local["interface_normal_blender"], (0.0, 0.0, -1.0))
        cand_diam = float(c_bd_local["interface_diameter"])
    else:
        cand_anchor = c_center
        cand_norm = Vector((0.0, 0.0, -1.0))
        cand_diam = max(1e-4, max(c_max.x - c_min.x, c_max.y - c_min.y))

    if explicit_transform:
        xform_mat = _build_transform_matrix(explicit_transform)
    else:
        fs = dict(fit_spec or {})
        u_scale = float(fs.get("uniform_scale", 1.0))
        if bool(fs.get("match_interface_diameter", False)) and host_interface_diameter > 1e-4 and cand_diam > 1e-4:
            u_scale = host_interface_diameter / cand_diam
        rot_eul = fs.get("rotation_euler_deg") or [0.0, 0.0, 0.0]
        off = Vector(tuple(float(x) for x in (fs.get("offset_blender") or [0.0, 0.0, 0.0])))
        rot_user = Euler(
            (math.radians(float(rot_eul[0])), math.radians(float(rot_eul[1])), math.radians(float(rot_eul[2]))), "XYZ"
        ).to_matrix().to_4x4()
        rot_align = Matrix.Identity(4)
        if bool(fs.get("align_normal", True)):
            # Orient PCA-derived candidate normal away from the cut toward the candidate body
            # so it is immune to 180-degree sign ambiguity.
            if (c_center - cand_anchor).dot(cand_norm) < 0.0:
                cand_norm = -cand_norm
            if cand_norm.length > 1e-6 and sock_norm.length > 1e-6:
                rot_align = cand_norm.rotation_difference(sock_norm).to_matrix().to_4x4()
        scl_m = Matrix.Diagonal(Vector((u_scale, u_scale, u_scale, 1.0)))
        xform_mat = Matrix.Translation(sock_pos + off) @ rot_user @ rot_align @ scl_m @ Matrix.Translation(-cand_anchor)

    cand_obj.matrix_world = xform_mat
    bpy.context.view_layer.update()

    # Common-world-coordinate boundary loop density measurement (post-fit, post-scale!)
    bm_h = bmesh.new()
    bm_h.from_mesh(host_obj.data)
    host_bd_world = _measure_boundary_loops_bm(bm_h, host_obj.matrix_world)
    bm_h.free()

    bm_cw = bmesh.new()
    bm_cw.from_mesh(cand_obj.data)
    cand_bd_world = _measure_boundary_loops_bm(bm_cw, cand_obj.matrix_world)
    bm_cw.free()

    bvh_stats = _bvh_overlap_and_gap_stats(host_obj, cand_obj)
    # Signed axial separation along socket normal: positive = candidate sits clear above host rim
    bm_hw = bmesh.new()
    bm_hw.from_mesh(host_obj.data)
    h_bd_local = _measure_boundary_loops_bm(bm_hw, host_obj.matrix_world)
    bm_hw.free()
    host_ctr_w = Vector(tuple(h_bd_local["interface_centroid_blender"])) if h_bd_local["boundary_edge_count"] > 0 else sock_pos
    cand_ctr_w = Vector(tuple(cand_bd_world["interface_centroid_blender"])) if cand_bd_world["boundary_edge_count"] > 0 else (cand_obj.matrix_world @ cand_anchor)
    h_min_w, h_max_w = _world_aabb(host_obj)
    c_min_w, c_max_w = _world_aabb(cand_obj)
    host_body_ctr_w = 0.5 * (h_min_w + h_max_w)
    cand_body_ctr_w = 0.5 * (c_min_w + c_max_w)
    sock_norm_out = sock_norm.copy()
    if (cand_body_ctr_w - host_body_ctr_w).dot(sock_norm_out) < 0.0:
        sock_norm_out = -sock_norm_out
    signed_axial_sep = float((cand_ctr_w - host_ctr_w).dot(sock_norm_out))

    # Export non-destructive fitted preview GLB — strictly Host_Base + Candidate_Fitted ONLY.
    # NEVER bake Original_Ghost into fitted_preview.glb (prevents double-head / four-horn artifacts).
    out_prev = ""
    if fitted_preview_glb_path:
        host_obj.data.materials.clear()
        host_obj.data.materials.append(_make_flat_mat("Mat_F3D_HostBase", (0.64, 0.66, 0.70, 1.0), 0.56))
        cand_obj.data.materials.clear()
        cand_obj.data.materials.append(_make_flat_mat("Mat_F3D_CandidateFit", (0.20, 0.78, 0.70, 1.0), 0.44))
        export_objs = [host_obj, cand_obj]

        out = Path(fitted_preview_glb_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in export_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = host_obj
        bpy.ops.export_scene.gltf(
            filepath=str(out),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_yup=True,
            export_normals=bool(export_normals),
        )
        out_prev = str(out)

    h_bv = max(1, int(host_bd_world["boundary_vertex_count"]))
    c_bv = max(1, int(cand_bd_world["boundary_vertex_count"]))
    ratio = round(max(h_bv, c_bv) / min(h_bv, c_bv), 3) if (host_bd_world["boundary_vertex_count"] and cand_bd_world["boundary_vertex_count"]) else 0.0

    return {
        "computed_transform": _decompose_matrix_to_transform3d(xform_mat),
        "host_boundary_world": host_bd_world,
        "candidate_boundary_world": cand_bd_world,
        "common_coord_boundary_ratio": ratio,
        "signed_axial_separation": round(signed_axial_sep, 5),
        "collision_stats": bvh_stats,
        "fitted_preview_glb_path": out_prev,
        "candidate_aabb_world": [[round(float(x), 5) for x in v] for v in _world_aabb(cand_obj)],
    }


def _get_or_reset_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    else:
        for obj in list(col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    return col


def assemble_rigid_sockets(
    root_glb_path: str,
    root_name: str,
    attachments: list[dict[str, Any]],
    collection_name: str = "Forge3D_Assembly",
    output_glb_path: str = "",
    export_normals: bool = False,
) -> dict[str, Any]:
    """Build a non-destructive Mode 1 rigid socket hierarchy inside collection_name.

    Preserves Forge3D_Generated, Forge3D_Refined, and unrelated user objects untouched.
    Never welds rigid components. Evaluates BVHTree clearance for every attached child.
    """
    ensure_object_mode()
    col = _get_or_reset_collection(collection_name)
    root_obj = _import_glb_as_single_mesh(root_glb_path, f"Root_{root_name}", collection=col)
    _apply_object_transform_to_mesh(root_obj, root_obj.matrix_world.copy())
    root_obj["forge3d_role"] = "root_asset"

    clearance_reports: list[dict[str, Any]] = []
    created_sockets: list[str] = []
    created_children: list[str] = []

    depsgraph = bpy.context.evaluated_depsgraph_get()
    root_bvh = BVHTree.FromObject(root_obj, depsgraph)

    for att in attachments:
        sock_name = str(att.get("socket_name") or "mount")
        sock_id = str(att.get("socket_id") or sock_name)
        empty = bpy.data.objects.new(f"Socket_{sock_name}", None)
        empty.empty_display_type = "ARROWS"
        empty.empty_display_size = max(0.05, float(att.get("interface_radius", 0.08)))
        col.objects.link(empty)
        empty.parent = root_obj
        sock_xf_no_pivot = _build_transform_matrix(att.get("socket_transform"))
        sock_xf = sock_xf_no_pivot.copy()
        # Optional articulation pivot rotation (e.g., hinged chest lid or door leaf)
        pivot_angle_deg = float(att.get("pivot_angle_deg", 0.0))
        if abs(pivot_angle_deg) > 1e-4:
            p_axis = _normalize_vec(att.get("pivot_axis"), (1.0, 0.0, 0.0))
            rot_pivot = Matrix.Rotation(math.radians(pivot_angle_deg), 4, p_axis)
            sock_xf = sock_xf @ rot_pivot
        empty.matrix_local = sock_xf
        empty["forge3d_socket_id"] = sock_id
        empty["compatibility_tags"] = ",".join(att.get("compatibility_tags") or [])
        empty["attachment_mode"] = str(att.get("attachment_mode") or "rigid_socket")
        if att.get("rig_bone_hint"):
            empty["rig_bone_hint"] = str(att["rig_bone_hint"])
        created_sockets.append(empty.name)

        child_glb = str(att.get("child_glb_path") or "")
        if child_glb and Path(child_glb).exists():
            child_name = str(att.get("child_name") or sock_name)
            child_obj = _import_glb_as_single_mesh(child_glb, child_name, collection=col)
            _apply_object_transform_to_mesh(child_obj, child_obj.matrix_world.copy())
            child_obj.parent = empty
            # Child local offset relative to socket frame
            if att.get("child_local_transform"):
                child_obj.matrix_local = _build_transform_matrix(att["child_local_transform"])
            elif att.get("child_world_transform"):
                # Fitted replacement sits at exact world transform at 0° and articulates with socket pivot
                child_obj.matrix_local = sock_xf_no_pivot.inverted_safe() @ _build_transform_matrix(att["child_world_transform"])
            else:
                # Place child mesh in socket-local coords so world matches authored placement
                child_obj.matrix_local = sock_xf_no_pivot.inverted_safe()
            child_obj["forge3d_component_id"] = str(att.get("component_id") or "")
            child_obj["forge3d_role"] = str(att.get("role_tag") or "")
            created_children.append(child_obj.name)

            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            child_bvh = BVHTree.FromObject(child_obj, depsgraph)
            overlaps = root_bvh.overlap(child_bvh)
            clearance_reports.append(
                {
                    "socket_name": empty.name,
                    "child_name": child_obj.name,
                    "pivot_angle_deg": pivot_angle_deg,
                    "overlap_pair_count": len(overlaps),
                    "collision_detected": len(overlaps) > 0,
                }
            )

    bpy.context.view_layer.update()
    exported_path = ""
    if output_glb_path:
        export_res = export_assembly_glb(output_glb_path, collection_name=collection_name, export_normals=export_normals)
        exported_path = export_res["path"]

    fp = get_collection_fingerprint(collection_name)
    return {
        "collection_name": collection_name,
        "root_object": root_obj.name,
        "sockets": created_sockets,
        "children": created_children,
        "clearance_reports": clearance_reports,
        "fingerprint": fp,
        "output_glb_path": exported_path,
    }


def export_assembly_glb(
    path: str,
    collection_name: str = "Forge3D_Assembly",
    export_normals: bool = False,
) -> dict[str, Any]:
    """Export ONLY the specified assembly collection preserving hierarchy, Socket_* empties & extras."""
    col = bpy.data.collections.get(collection_name)
    if col is None:
        raise ValueError(f"Collection '{collection_name}' does not exist in Blender scene.")
    objs = list(col.objects)
    if not objs:
        raise ValueError(f"Collection '{collection_name}' is empty.")

    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_yup=True,
        export_normals=bool(export_normals),
        export_extras=True,
    )
    return {
        "path": str(out),
        "size_bytes": out.stat().st_size if out.exists() else 0,
        "object_count": len(objs),
        "collection_name": collection_name,
    }


def _cyclic_nearest_index(loop_a: list[bmesh.types.BMVert], target: Vector) -> int:
    best_i = 0
    best_d = float("inf")
    for i, v in enumerate(loop_a):
        d = (v.co - target).length_squared
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _zipper_bridge_two_loops(
    bm: bmesh.types.BMesh,
    loop_a: list[bmesh.types.BMVert],
    loop_b: list[bmesh.types.BMVert],
    normal_hint: Vector,
    insert_mid_ring: bool = False,
) -> tuple[list[bmesh.types.BMFace], list[bmesh.types.BMVert]]:
    """Ordered cyclic monotone triangle zipper bridging loop_a to loop_b (handles unequal counts)."""
    n_a, n_b = len(loop_a), len(loop_b)
    if n_a < 3 or n_b < 3:
        raise ValueError(f"Boundary loops too small to bridge: {n_a} vs {n_b}")

    c_a = _loop_centroid(loop_a)
    c_b = _loop_centroid(loop_b)
    # Match loop cyclic winding around interface normal
    if _loop_orientation_sign(loop_a, c_a, normal_hint) < 0:
        loop_a = list(reversed(loop_a))
    if _loop_orientation_sign(loop_b, c_b, normal_hint) < 0:
        loop_b = list(reversed(loop_b))

    # Align start index of loop_b to nearest vertex to loop_a[0]
    off_b = _cyclic_nearest_index(loop_b, loop_a[0].co)
    loop_b = loop_b[off_b:] + loop_b[:off_b]

    def _stitch_pair(la: list[bmesh.types.BMVert], lb: list[bmesh.types.BMVert]) -> list[bmesh.types.BMFace]:
        na, nb = len(la), len(lb)
        ia, ib = 0, 0
        created: list[bmesh.types.BMFace] = []
        while ia < na or ib < nb:
            a0 = la[ia % na]
            a1 = la[(ia + 1) % na]
            b0 = lb[ib % nb]
            b1 = lb[(ib + 1) % nb]
            if ia == na:
                tri = (a0, b1, b0)
                ib += 1
            elif ib == nb:
                tri = (a0, a1, b0)
                ia += 1
            else:
                # Advance whichever diagonal produces shorter/more balanced edge (monotone zipper)
                d_a = (a1.co - b0.co).length_squared
                d_b = (a0.co - b1.co).length_squared
                if (ia + 1) / na <= (ib + 1) / nb and d_a <= d_b * 1.35:
                    tri = (a0, a1, b0)
                    ia += 1
                else:
                    tri = (a0, b1, b0)
                    ib += 1
            if tri[0] == tri[1] or tri[1] == tri[2] or tri[0] == tri[2]:
                continue
            try:
                created.append(bm.faces.new(tri))
            except ValueError:
                pass
        return created

    mid_verts: list[bmesh.types.BMVert] = []
    if insert_mid_ring:
        n_mid = max(n_a, n_b)
        mid_loop: list[bmesh.types.BMVert] = []
        for k in range(n_mid):
            t = k / n_mid
            pa = loop_a[int(round(t * n_a)) % n_a].co
            pb = loop_b[int(round(t * n_b)) % n_b].co
            mid_v = bm.verts.new((pa + pb) * 0.5)
            mid_loop.append(mid_v)
            mid_verts.append(mid_v)
        f1 = _stitch_pair(loop_a, mid_loop)
        f2 = _stitch_pair(mid_loop, loop_b)
        return f1 + f2, mid_verts

    return _stitch_pair(loop_a, loop_b), mid_verts


def _collar_geodesic_weights(
    bm: bmesh.types.BMesh,
    seed_verts: set[int],
    max_dist: float,
    hard_locked_verts: set[int],
) -> dict[int, float]:
    """Bounded Dijkstra geodesic smoothstep weights strictly inside max_dist from bridge seam."""
    bm.verts.ensure_lookup_table()
    dist: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    for vi in seed_verts:
        if vi in hard_locked_verts:
            continue
        dist[vi] = 0.0
        heapq.heappush(heap, (0.0, vi))

    while heap:
        cd, cv = heapq.heappop(heap)
        if cd > dist.get(cv, float("inf")) + 1e-12:
            continue
        v = bm.verts[cv]
        for e in v.link_edges:
            ov = e.other_vert(v)
            oi = ov.index
            if oi in hard_locked_verts:
                continue
            nd = cd + (ov.co - v.co).length
            if nd <= max_dist and nd < dist.get(oi, float("inf")):
                dist[oi] = nd
                heapq.heappush(heap, (nd, oi))

    weights: dict[int, float] = {}
    inv_d = 1.0 / max(max_dist, 1e-6)
    for vi, d in dist.items():
        t = min(1.0, max(0.0, d * inv_d))
        s = t * t * (3.0 - 2.0 * t)
        weights[vi] = 1.0 - s
    return weights


def _taubin_smooth_weighted(bm: bmesh.types.BMesh, weights: dict[int, float], passes: int = 3) -> None:
    """Volume-preserving localized Taubin smoothing strictly on weighted collar vertices."""
    if not weights or passes <= 0:
        return
    bm.verts.ensure_lookup_table()
    active_ids = [vi for vi, w in weights.items() if w > 1e-4]
    for _ in range(passes):
        for lam in (0.33, -0.34):
            deltas: dict[int, Vector] = {}
            for vi in active_ids:
                v = bm.verts[vi]
                if not v.is_valid:
                    continue
                nbs = [e.other_vert(v) for e in v.link_edges if e.other_vert(v).is_valid]
                if not nbs:
                    continue
                avg = sum((nb.co for nb in nbs), Vector((0.0, 0.0, 0.0))) / len(nbs)
                deltas[vi] = (avg - v.co) * (lam * weights[vi])
            for vi, d in deltas.items():
                if vi < len(bm.verts) and bm.verts[vi].is_valid:
                    bm.verts[vi].co += d


def _loop_arclength_params(coords: list[Vector]) -> tuple[list[float], float]:
    """Return normalized cumulative arc-length parameters s in [0, 1) and total perimeter."""
    n = len(coords)
    if n == 0:
        return [], 0.0
    cum = [0.0]
    for i in range(n):
        d = (coords[(i + 1) % n] - coords[i]).length
        cum.append(cum[-1] + d)
    perim = cum[-1]
    if perim < 1e-12:
        return [i / max(1, n) for i in range(n)], 0.0
    return [cum[i] / perim for i in range(n)], perim


def _sample_closed_polyline(coords: list[Vector], s_vals: list[float], s_q: float) -> Vector:
    """Linear periodic interpolation on a closed polyline parametrized by s in [0, 1)."""
    n = len(coords)
    if n == 0:
        return Vector((0.0, 0.0, 0.0))
    if n == 1:
        return coords[0].copy()
    sq = s_q % 1.0
    # Binary search interval [s_vals[lo], s_vals[hi]]
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if s_vals[mid] <= sq:
            lo = mid
        else:
            hi = mid - 1
    i0 = lo
    i1 = (i0 + 1) % n
    s0 = s_vals[i0]
    s1 = s_vals[i1] if i1 > 0 else 1.0
    span = s1 - s0
    if span < 1e-12:
        return coords[i0].copy()
    t = max(0.0, min(1.0, (sq - s0) / span))
    return coords[i0].lerp(coords[i1], t)


def _optimal_cyclic_shift(
    coords_a: list[Vector],
    s_a: list[float],
    coords_b: list[Vector],
    s_b: list[float],
    m_samples: int = 64,
) -> float:
    """Find arc-length shift delta_s in [0, 1) minimizing L2 distance between aligned loops."""
    pts_a = [_sample_closed_polyline(coords_a, s_a, k / m_samples) for k in range(m_samples)]
    pts_b = [_sample_closed_polyline(coords_b, s_b, k / m_samples) for k in range(m_samples)]
    best_shift = 0
    best_cost = float("inf")
    for sh in range(m_samples):
        cost = 0.0
        for k in range(m_samples):
            d = pts_a[k] - pts_b[(k + sh) % m_samples]
            cost += d.length_squared
            if cost >= best_cost:
                break
        if cost < best_cost:
            best_cost = cost
            best_shift = sh
    return best_shift / m_samples


def _estimate_loop_tangents(
    loop_verts: list[bmesh.types.BMVert],
    advance_dir: Vector,
    smooth_passes: int = 5,
) -> list[Vector]:
    """Estimate smooth outward-advancing surface tangents from 1-ring + 2-ring interior neighbors.

    Combining 1-ring and 2-ring neighbors damps micro-scale noise (e.g., reptile scales, beard,
    fabric creases) so Hermite transitions stay organic and ridge-free.
    """
    n = len(loop_verts)
    loop_set = {v.index for v in loop_verts}
    tangents: list[Vector] = []
    for v in loop_verts:
        acc1 = Vector((0.0, 0.0, 0.0))
        cnt1 = 0
        ring1: set[bmesh.types.BMVert] = set()
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov.index not in loop_set:
                ring1.add(ov)
                dv = v.co - ov.co
                ln = dv.length
                if ln > 1e-8:
                    acc1 += dv / ln
                    cnt1 += 1
        acc2 = Vector((0.0, 0.0, 0.0))
        cnt2 = 0
        seen2 = {v} | ring1
        for r1 in ring1:
            for e2 in r1.link_edges:
                ov2 = e2.other_vert(r1)
                if ov2 in seen2 or ov2.index in loop_set:
                    continue
                seen2.add(ov2)
                dv2 = r1.co - ov2.co
                ln2 = dv2.length
                if ln2 > 1e-8:
                    acc2 += dv2 / ln2
                    cnt2 += 1
        t1 = (acc1 / cnt1) if cnt1 > 0 else advance_dir.copy()
        t2 = (acc2 / cnt2) if cnt2 > 0 else t1
        if t1.length > 1e-6:
            t1.normalize()
        if t2.length > 1e-6:
            t2.normalize()
        t = (t1 * 0.45 + t2 * 0.55) if cnt2 > 0 else t1
        if t.length < 1e-6:
            t = advance_dir.copy()
        else:
            t.normalize()
        # Blend lightly with advance_dir and enforce monotonic forward progression
        t = (t * 0.55 + advance_dir * 0.45)
        if t.length < 1e-6:
            t = advance_dir.copy()
        t.normalize()
        dot_n = t.dot(advance_dir)
        if dot_n < 0.35:
            t = (t + advance_dir * (0.35 - dot_n + 0.15)).normalized()
        tangents.append(t)

    # Circularly smooth tangent field so loft transitions stay ridge-free
    for _ in range(smooth_passes):
        nxt: list[Vector] = []
        for i in range(n):
            avg = tangents[(i - 1) % n] * 0.25 + tangents[i] * 0.5 + tangents[(i + 1) % n] * 0.25
            if avg.length < 1e-6:
                avg = advance_dir.copy()
            nxt.append(avg.normalized())
        tangents = nxt
    return tangents


def _condition_boundary_edges(
    bm: bmesh.types.BMesh,
    loop_centroid_hint: Vector,
    l_target: float,
    hard_boxes: list[tuple[Vector, Vector]],
) -> tuple[int, int]:
    """Eliminate bisect micro-edges & overly long spans strictly on one open boundary loop.

    Blender 5.2 invariant: `bmesh.ops.subdivide_edges` invalidates ALL Python BMVert handles
    across the entire BMesh (even on unrelated islands). Therefore this routine accepts a
    centroid hint + coordinate `hard_boxes` and re-acquires the live boundary loop via
    `_find_live_loop_nearest` after any triangulate or subdivide_edges call.
    """
    collapsed = 0
    split = 0
    min_len = l_target * 0.45
    max_len = l_target * 1.90

    def _is_locked(v: bmesh.types.BMVert) -> bool:
        return bool(hard_boxes and _point_in_any_box(v.co, hard_boxes))

    loop_vset: set[bmesh.types.BMVert] = set(_find_live_loop_nearest(bm, loop_centroid_hint))
    if not loop_vset:
        return 0, 0

    # 0. Triangulate any quads/n-gons created by bisect_plane along the open boundary loop
    # so the manifold-safe triangle collapse pass never skips non-triangle rim faces.
    rim_ngons = list({
        f for v in loop_vset if v.is_valid
        for f in v.link_faces if f.is_valid and len(f.verts) > 3
    })
    if rim_ngons:
        bmesh.ops.triangulate(bm, faces=rim_ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        loop_vset = set(_find_live_loop_nearest(bm, loop_centroid_hint))

    # 1. Iterative micro-edge collapse (up to 14 passes; strictly boundary-only, >= 24 verts)
    for _ in range(14):
        loop_vset = {v for v in loop_vset if v.is_valid}
        if len(loop_vset) <= 24:
            break
        short_edges: list[bmesh.types.BMEdge] = []
        seen_e: set[bmesh.types.BMEdge] = set()
        for v in loop_vset:
            for e in v.link_edges:
                if e in seen_e or not e.is_valid or len(e.link_faces) != 1:
                    continue
                seen_e.add(e)
                v0, v1 = e.verts[0], e.verts[1]
                if _is_locked(v0) or _is_locked(v1):
                    continue
                if v0 not in loop_vset or v1 not in loop_vset:
                    continue
                if e.calc_length() < min_len:
                    short_edges.append(e)
        if not short_edges:
            break
        short_edges.sort(key=lambda ed: ed.calc_length())
        used_verts: set[bmesh.types.BMVert] = set()
        batch: list[bmesh.types.BMEdge] = []
        for e in short_edges:
            v0, v1 = e.verts[0], e.verts[1]
            if v0 in used_verts or v1 in used_verts:
                continue
            f_inc = e.link_faces[0]
            if len(f_inc.verts) != 3:
                continue
            if any(ed != e and len(ed.link_faces) == 1 for ed in f_inc.edges):
                continue
            used_verts.add(v0)
            used_verts.add(v1)
            batch.append(e)
            if len(loop_vset) - len(batch) <= 24:
                break
        if not batch:
            break
        res = bmesh.ops.collapse(bm, edges=batch, uvs=False)
        collapsed += len(batch)
        for g in ((res or {}).get("geom") or []):
            if isinstance(g, bmesh.types.BMVert) and g.is_valid:
                loop_vset.add(g)

    # 2. Split overly long boundary edges so adjacent ring spacing stays uniform.
    # Re-acquire live loop immediately after subdivide_edges/triangulate!
    for _ in range(2):
        loop_vset = set(_find_live_loop_nearest(bm, loop_centroid_hint))
        if not loop_vset:
            break
        long_edges: list[bmesh.types.BMEdge] = []
        seen_le: set[bmesh.types.BMEdge] = set()
        for v in loop_vset:
            for e in v.link_edges:
                if e in seen_le or not e.is_valid or len(e.link_faces) != 1:
                    continue
                seen_le.add(e)
                v0, v1 = e.verts[0], e.verts[1]
                if v0 in loop_vset and v1 in loop_vset and (not _is_locked(v0)) and (not _is_locked(v1)):
                    if e.calc_length() > max_len:
                        long_edges.append(e)
        if not long_edges:
            break
        sub_res = bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=False)
        split += len(long_edges)
        adj_faces = list({
            g for g in ((sub_res or {}).get("geom") or [])
            if isinstance(g, bmesh.types.BMFace) and g.is_valid and len(g.verts) > 3
        })
        if adj_faces:
            bmesh.ops.triangulate(bm, faces=adj_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    return collapsed, split


def _stitch_rings_arclength(
    bm: bmesh.types.BMesh,
    ring_a: list[bmesh.types.BMVert],
    s_a: list[float],
    ring_b: list[bmesh.types.BMVert],
    s_b: list[float],
) -> list[bmesh.types.BMFace]:
    """Arc-length-parametrized monotone triangle zipper with zero index-ratio phase drift."""
    na, nb = len(ring_a), len(ring_b)
    sa_ext = s_a + [1.0]
    sb_ext = s_b + [1.0]
    ia, ib = 0, 0
    created: list[bmesh.types.BMFace] = []
    while ia < na or ib < nb:
        a0 = ring_a[ia % na]
        a1 = ring_a[(ia + 1) % na]
        b0 = ring_b[ib % nb]
        b1 = ring_b[(ib + 1) % nb]
        if ia == na:
            tri = (a0, b1, b0)
            ib += 1
        elif ib == nb:
            tri = (a0, a1, b0)
            ia += 1
        else:
            # Prefer advancing the side whose next arc-length parameter lags less,
            # breaking ties by shorter diagonal length for high triangle quality.
            d_a = (a1.co - b0.co).length_squared
            d_b = (a0.co - b1.co).length_squared
            pa_nxt = sa_ext[ia + 1]
            pb_nxt = sb_ext[ib + 1]
            if pa_nxt < pb_nxt - 0.015:
                advance_a = True
            elif pb_nxt < pa_nxt - 0.015:
                advance_a = False
            else:
                advance_a = d_a <= d_b
            if advance_a:
                tri = (a0, a1, b0)
                ia += 1
            else:
                tri = (a0, b1, b0)
                ib += 1
        if tri[0] == tri[1] or tri[1] == tri[2] or tri[0] == tri[2]:
            continue
        try:
            created.append(bm.faces.new(tri))
        except ValueError:
            pass
    return created


def _tri_min_angle_rad(p0: Vector, p1: Vector, p2: Vector) -> float:
    e0 = p1 - p0
    e1 = p2 - p1
    e2 = p0 - p2
    l0, l1, l2 = e0.length, e1.length, e2.length
    if l0 < 1e-12 or l1 < 1e-12 or l2 < 1e-12:
        return 0.0
    c0 = max(-1.0, min(1.0, (-e2).dot(e0) / (l2 * l0)))
    c1 = max(-1.0, min(1.0, (-e0).dot(e1) / (l0 * l1)))
    c2 = max(-1.0, min(1.0, (-e1).dot(e2) / (l1 * l2)))
    return min(math.acos(c0), math.acos(c1), math.acos(c2))


def _flip_internal_bridge_edges(
    bm: bmesh.types.BMesh,
    bridge_face_set: set[bmesh.types.BMFace],
    passes: int = 2,
) -> int:
    """Delaunay-style edge flipping strictly on internal bridge edges to raise min angle."""
    flipped_total = 0
    for _ in range(passes):
        candidates = list({
            e for f in bridge_face_set if f.is_valid
            for e in f.edges if e.is_valid and len(e.link_faces) == 2
            and e.link_faces[0] in bridge_face_set and e.link_faces[1] in bridge_face_set
            and len(e.link_faces[0].verts) == 3 and len(e.link_faces[1].verts) == 3
        })
        flipped_pass = 0
        for e in candidates:
            if not e.is_valid or len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if not (f0.is_valid and f1.is_valid):
                continue
            v0, v1 = e.verts[0], e.verts[1]
            opp0 = next((v for v in f0.verts if v != v0 and v != v1), None)
            opp1 = next((v for v in f1.verts if v != v0 and v != v1), None)
            if opp0 is None or opp1 is None or opp0 == opp1:
                continue
            # Avoid creating duplicate edge
            if bm.edges.get((opp0, opp1)) is not None:
                continue
            # Ensure convex-enough quad before flipping
            n0 = f0.normal
            n1 = f1.normal
            if n0.length < 1e-8 or n1.length < 1e-8 or n0.dot(n1) < 0.25:
                continue
            ang_before = min(
                _tri_min_angle_rad(v0.co, v1.co, opp0.co),
                _tri_min_angle_rad(v1.co, v0.co, opp1.co),
            )
            ang_after = min(
                _tri_min_angle_rad(opp0.co, opp1.co, v0.co),
                _tri_min_angle_rad(opp1.co, opp0.co, v1.co),
            )
            if ang_after <= ang_before + 0.02:
                continue
            # Ensure flipped triangles don't invert against quad average normal
            n_ref = (n0 + n1).normalized()
            fn0 = (opp1.co - opp0.co).cross(v0.co - opp0.co)
            fn1 = (v1.co - opp0.co).cross(opp1.co - opp0.co)
            if fn0.length < 1e-10 or fn1.length < 1e-10:
                continue
            if fn0.normalized().dot(n_ref) < 0.25 or fn1.normalized().dot(n_ref) < 0.25:
                continue
            try:
                res = bmesh.ops.rotate_edges(bm, edges=[e], use_ccw=False)
                if (res or {}).get("edges"):
                    flipped_pass += 1
                    for f_chk in res["edges"][0].link_faces:
                        if f_chk.is_valid:
                            bridge_face_set.add(f_chk)
                            f_chk.normal_update()
            except Exception:
                pass
        flipped_total += flipped_pass
        if flipped_pass == 0:
            break
    return flipped_total


def _faces_agree_winding(f_ref: bmesh.types.BMFace, f_other: bmesh.types.BMFace, edge: bmesh.types.BMEdge) -> bool:
    """Return True iff f_ref and f_other traverse shared edge in OPPOSITE half-edge directions."""
    v0, v1 = edge.verts[0], edge.verts[1]
    def _dir(face: bmesh.types.BMFace) -> int:
        vs = list(face.verts)
        n = len(vs)
        for i in range(n):
            if vs[i] == v0 and vs[(i + 1) % n] == v1:
                return 1
            if vs[i] == v1 and vs[(i + 1) % n] == v0:
                return -1
        return 0
    d0 = _dir(f_ref)
    d1 = _dir(f_other)
    return (d0 * d1) < 0


def _align_bridge_normals_bfs(
    bridge_face_set: set[bmesh.types.BMFace],
    seed_host_faces: list[bmesh.types.BMFace],
    seam_center: Vector,
    n_hint: Vector,
) -> tuple[int, int]:
    """Propagate exact manifold half-edge winding from host boundary across all bridge faces.

    Returns (flipped_count, remaining_inconsistent_edges_count).
    """
    oriented: set[bmesh.types.BMFace] = {f for f in seed_host_faces if f.is_valid}
    queue: deque[bmesh.types.BMFace] = deque(oriented)
    flipped = 0

    if not queue:
        # Fallback: pick one bridge face aligned radially outward from seam_center
        first = next((f for f in bridge_face_set if f.is_valid), None)
        if first is None:
            return 0, 0
        first.normal_update()
        rad = first.calc_center_median() - seam_center
        rad_t = rad - n_hint * rad.dot(n_hint)
        if rad_t.length > 1e-6 and first.normal.dot(rad_t.normalized()) < 0.0:
            first.normal_flip()
            flipped += 1
        oriented.add(first)
        queue.append(first)

    while queue:
        cur = queue.popleft()
        for e in cur.edges:
            if len(e.link_faces) != 2:
                continue
            nxt = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
            if not nxt.is_valid or nxt not in bridge_face_set or nxt in oriented:
                continue
            if not _faces_agree_winding(cur, nxt, e):
                nxt.normal_flip()
                flipped += 1
            oriented.add(nxt)
            queue.append(nxt)

    # Audit remaining inconsistent edges touching bridge faces
    inconsistent = 0
    seen_e: set[bmesh.types.BMEdge] = set()
    for f in bridge_face_set:
        if not f.is_valid:
            continue
        for e in f.edges:
            if e in seen_e or len(e.link_faces) != 2:
                continue
            seen_e.add(e)
            f0, f1 = e.link_faces[0], e.link_faces[1]
            if not _faces_agree_winding(f0, f1, e):
                inconsistent += 1
    return flipped, inconsistent


def _tri_tri_intersect_narrow(
    a0: Vector, a1: Vector, a2: Vector,
    b0: Vector, b1: Vector, b2: Vector,
) -> bool:
    """Exact narrow-phase interior triangle-triangle intersection test (excludes shared edges)."""
    for p, q in ((a0, a1), (a1, a2), (a2, a0)):
        seg = q - p
        ln2 = seg.length_squared
        if ln2 <= 1e-14:
            continue
        hit = intersect_ray_tri(b0, b1, b2, seg, p, True)
        if hit is not None:
            t = (hit - p).dot(seg) / ln2
            if 1e-5 < t < 1.0 - 1e-5:
                return True
    for p, q in ((b0, b1), (b1, b2), (b2, b0)):
        seg = q - p
        ln2 = seg.length_squared
        if ln2 <= 1e-14:
            continue
        hit = intersect_ray_tri(a0, a1, a2, seg, p, True)
        if hit is not None:
            t = (hit - p).dot(seg) / ln2
            if 1e-5 < t < 1.0 - 1e-5:
                return True
    return False


def _export_seam_diagnostic_glbs(
    bm: bmesh.types.BMesh,
    bridge_face_set: set[bmesh.types.BMFace],
    sliver_set: set[bmesh.types.BMFace],
    moderate_set: set[bmesh.types.BMFace],
    defect_set: set[bmesh.types.BMFace],
    diag_glb_path: str,
    bridge_only_glb_path: str,
    export_normals: bool = False,
) -> None:
    """Export color-coded triangle quality overlay GLB & bridge-only wireframe GLB."""
    # 1. Color-coded full mesh diagnostic GLB
    me_diag = bpy.data.meshes.new("SeamDiagMesh")
    obj_diag = bpy.data.objects.new("SeamDiag", me_diag)
    bpy.context.scene.collection.objects.link(obj_diag)
    bm.to_mesh(me_diag)
    mat_base = _make_flat_mat("Mat_Diag_Base", (0.72, 0.74, 0.77, 1.0), 0.50)
    mat_good = _make_flat_mat("Mat_Diag_GoodBridge", (0.14, 0.78, 0.50, 1.0), 0.42)
    mat_mod = _make_flat_mat("Mat_Diag_ModerateAR", (0.95, 0.80, 0.16, 1.0), 0.42)
    mat_sliv = _make_flat_mat("Mat_Diag_Sliver", (0.92, 0.18, 0.18, 1.0), 0.40)
    mat_def = _make_flat_mat("Mat_Diag_Defect", (0.88, 0.12, 0.88, 1.0), 0.35)
    for m in (mat_base, mat_good, mat_mod, mat_sliv, mat_def):
        me_diag.materials.append(m)
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    for f in bm.faces:
        fi = f.index
        if fi >= len(me_diag.polygons):
            continue
        if f in defect_set:
            me_diag.polygons[fi].material_index = 4
        elif f in sliver_set:
            me_diag.polygons[fi].material_index = 3
        elif f in moderate_set:
            me_diag.polygons[fi].material_index = 2
        elif f in bridge_face_set:
            me_diag.polygons[fi].material_index = 1
        else:
            me_diag.polygons[fi].material_index = 0
    me_diag.update()
    _export_single_object_glb(obj_diag, diag_glb_path, export_normals=export_normals)
    bpy.data.objects.remove(obj_diag, do_unlink=True)
    bpy.data.meshes.remove(me_diag, do_unlink=True)

    # 2. Pure bridge-only GLB for crisp localized seam-only wireframe renders
    bm_br = bmesh.new()
    vmap: dict[int, bmesh.types.BMVert] = {}
    for f in bridge_face_set:
        if not f.is_valid:
            continue
        fvs = []
        for v in f.verts:
            nv = vmap.get(v.index)
            if nv is None:
                nv = bm_br.verts.new(v.co)
                vmap[v.index] = nv
            fvs.append(nv)
        if len(fvs) >= 3:
            try:
                bm_br.faces.new(fvs)
            except ValueError:
                pass
    bm_br.normal_update()
    me_br = bpy.data.meshes.new("SeamBridgeOnlyMesh")
    obj_br = bpy.data.objects.new("SeamBridgeOnly", me_br)
    bpy.context.scene.collection.objects.link(obj_br)
    bm_br.to_mesh(me_br)
    bm_br.free()
    _export_single_object_glb(obj_br, bridge_only_glb_path, export_normals=False)
    bpy.data.objects.remove(obj_br, do_unlink=True)
    bpy.data.meshes.remove(me_br, do_unlink=True)


def integrate_component_seam(
    host_glb_path: str,
    candidate_glb_path: str,
    fit_transform: dict[str, Any] | None = None,
    *,
    collar_width_frac: float = 0.04,
    taubin_iterations: int = 3,
    protected_aabbs: list[Any] | None = None,
    expected_scale_range: tuple[float, float] = (0.05, 6.0),
    output_glb_path: str = "",
    export_normals: bool = False,
    component_label: str = "component",
) -> dict[str, Any]:
    """Mode 2 universal multi-ring Hermite localized seam integration with strict 13-check gate.

    Key 4.5B.1 upgrades (strictly asset-agnostic, zero global remesh/smooth/decimate):
      - Auto-resolves moderate tucked-in/crossing candidate rims within collar band (fails deep collisions)
      - Boundary-loop conditioning removes bisect micro-edges & splits overly long edges
      - Arc-length parametrization + global optimal cyclic phase alignment (zero twist/drift)
      - Smooth multi-ring cubic Hermite transition loft (caps density jump <= 1.35x per ring)
      - Quality-aware internal bridge edge flipping + exact BFS half-edge normal propagation
      - Exact narrow-phase triangle-triangle self-intersection check (separates BVH broad vs confirmed)
      - Strict safety gate statuses (NEVER downgrades threshold breaches to warning)
    """
    t0 = time.monotonic()
    ensure_object_mode()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    host_obj = _import_glb_as_single_mesh(host_glb_path, "Host_Seam")
    cand_obj = _import_glb_as_single_mesh(candidate_glb_path, "Cand_Seam")
    _apply_object_transform_to_mesh(host_obj, host_obj.matrix_world.copy())
    xf_mat = _build_transform_matrix(fit_transform)
    _apply_object_transform_to_mesh(cand_obj, xf_mat @ cand_obj.matrix_world.copy())

    h_min0, h_max0 = _world_aabb(host_obj)
    c_min0, c_max0 = _world_aabb(cand_obj)
    host_body_ctr = 0.5 * (h_min0 + h_max0)
    cand_body_ctr = 0.5 * (c_min0 + c_max0)
    cand_face_count = max(1, len(cand_obj.data.polygons))

    hard_boxes = _extract_aabb_list(protected_aabbs)

    bm_h0 = bmesh.new()
    bm_h0.from_mesh(host_obj.data)
    host_bd = _measure_boundary_loops_bm(bm_h0, Matrix.Identity(4))
    bm_h0.free()

    bm_c0 = bmesh.new()
    bm_c0.from_mesh(cand_obj.data)
    cand_bd = _measure_boundary_loops_bm(bm_c0, Matrix.Identity(4))
    bm_c0.free()

    # Track host vs candidate geometry after join
    bpy.ops.object.select_all(action="DESELECT")
    host_obj.select_set(True)
    cand_obj.select_set(True)
    bpy.context.view_layer.objects.active = host_obj
    bpy.ops.object.join()
    merged_obj = host_obj
    merged_obj.name = f"Assembled_{component_label}"

    bm = bmesh.new()
    bm.from_mesh(merged_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()

    def _pick_interface_loops(all_loops: list[list[bmesh.types.BMVert]]) -> tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]:
        cand_loops = [lp for lp in all_loops if len(lp) >= 8]
        if len(cand_loops) < 2:
            cand_loops = all_loops
        h_ctr = Vector(tuple(host_bd["interface_centroid_blender"]))
        c_ctr = Vector(tuple(cand_bd["interface_centroid_blender"]))
        la_idx = min(range(len(cand_loops)), key=lambda i: (_loop_centroid(cand_loops[i]) - h_ctr).length_squared)
        remaining = [i for i in range(len(cand_loops)) if i != la_idx]
        lb_idx = min(remaining, key=lambda i: (_loop_centroid(cand_loops[i]) - c_ctr).length_squared)
        return cand_loops[la_idx], cand_loops[lb_idx]

    loops = _extract_ordered_boundary_loops(bm, Matrix.Identity(4))
    if len(loops) < 2:
        bm.free()
        raise RuntimeError(
            f"Expected >= 2 open boundary loops (host + candidate) for seam bridge, found {len(loops)}."
        )

    loop_a, loop_b = _pick_interface_loops(loops)
    c_a = _loop_centroid(loop_a)
    c_b = _loop_centroid(loop_b)
    n_hint = _normalize_vec(host_bd["interface_normal_blender"], (0.0, 0.0, 1.0))
    # Orient n_hint unambiguously outward from host body toward candidate body (immune to PCA 180° flip!)
    if (cand_body_ctr - host_body_ctr).dot(n_hint) < 0.0:
        n_hint = -n_hint

    iface_diam = max(float(host_bd["interface_diameter"]), float(cand_bd["interface_diameter"]), 0.02)
    signed_axial_sep_raw = float((c_b - c_a).dot(n_hint))
    signed_axial_sep_post = signed_axial_sep_raw
    min_safe_gap = max(0.006, 0.028 * iface_diam)
    receded_faces_count = 0
    collision_status = "passed"
    collision_detail = ""

    # Step A: Detect tucked-in / crossing candidate rim along host normal (prevents 180-deg U-turn fold!)
    if signed_axial_sep_raw < -0.12 * iface_diam:
        collision_status = "failed"
        collision_detail = (
            f"Deep rim interpenetration: signed axial separation {signed_axial_sep_raw:.5f} "
            f"(< {-0.12*iface_diam:.5f}); reposition candidate upward along socket axis."
        )
    elif signed_axial_sep_raw < min_safe_gap:
        # Recede ONLY immediate candidate-side faces below host_plane + min_safe_gap (never protected verts!)
        cut_plane_z = c_a.dot(n_hint) + min_safe_gap
        # BFS strictly on candidate component starting from loop_b to stay strictly localized
        cand_rim_del: set[bmesh.types.BMFace] = set()
        seen_cf: set[bmesh.types.BMFace] = set()
        q_cf: deque[bmesh.types.BMFace] = deque(f for v in loop_b for f in v.link_faces if f.is_valid)
        while q_cf:
            f = q_cf.popleft()
            if f in seen_cf:
                continue
            seen_cf.add(f)
            fc = f.calc_center_median()
            if fc.dot(n_hint) < cut_plane_z:
                if hard_boxes and any(_point_in_any_box(v.co, hard_boxes) for v in f.verts):
                    collision_status = "failed"
                    collision_detail = "Rim recession blocked by protected region."
                    break
                cand_rim_del.add(f)
                for v in f.verts:
                    for nf in v.link_faces:
                        if nf.is_valid and nf not in seen_cf:
                            q_cf.append(nf)
        if collision_status != "failed" and len(cand_rim_del) > int(cand_face_count * 0.15):
            collision_status = "failed"
            collision_detail = (
                f"Rim recession aborted: {len(cand_rim_del)} faces exceeds 15% cap of candidate "
                f"({cand_face_count:,} faces). Reposition candidate outward along socket axis."
            )
            cand_rim_del.clear()
        if collision_status != "failed" and cand_rim_del:
            # Also clip cleanly at cut_plane_z if needed so new rim is crisp & planar
            cand_rim_list = list(cand_rim_del)
            bmesh.ops.delete(bm, geom=cand_rim_list, context="FACES")
            orph = [v for v in bm.verts if len(v.link_faces) == 0]
            if orph:
                bmesh.ops.delete(bm, geom=orph, context="VERTS")
            receded_faces_count = len(cand_rim_list)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()
            loops = _extract_ordered_boundary_loops(bm, Matrix.Identity(4))
            if len(loops) < 2:
                bm.free()
                raise RuntimeError("Rim recession eliminated candidate boundary loop.")
            loop_a, loop_b = _pick_interface_loops(loops)
            c_a = _loop_centroid(loop_a)
            c_b = _loop_centroid(loop_b)
        signed_axial_sep_post = float((c_b - c_a).dot(n_hint))
        if collision_status == "passed":
            collision_detail = (
                f"Auto-receded {receded_faces_count} tucked-in candidate rim faces; "
                f"axial separation {signed_axial_sep_raw:.5f} -> {signed_axial_sep_post:.5f}"
            )
    else:
        signed_axial_sep_post = signed_axial_sep_raw
        collision_detail = f"Clean non-crossing axial separation before bridge: {signed_axial_sep_raw:.5f}"

    # Step B: Condition both open boundary loops (eliminates bisect micro-edges & long spans).
    # Pass centroid hints + coordinate hard_boxes so Blender 5.2 subdivide_edges handle
    # invalidation on loop A can never kill loop B conditioning!
    c_a_hint = c_a.copy()
    c_b_hint = c_b.copy()
    med_el_a = max(1e-5, float(host_bd["edge_length_median"] or host_bd["edge_length_mean"]))
    med_el_b = max(1e-5, float(cand_bd["edge_length_median"] or cand_bd["edge_length_mean"]))
    l_target = max(min(max(med_el_a, med_el_b) * 1.4, iface_diam * 0.055), iface_diam * 0.0085)
    col_a, spl_a = _condition_boundary_edges(bm, c_a_hint, l_target, hard_boxes)
    col_b, spl_b = _condition_boundary_edges(bm, c_b_hint, l_target, hard_boxes)

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()

    # Re-extract conditioned loops & orient cleanly
    loops = _extract_ordered_boundary_loops(bm, Matrix.Identity(4))
    if len(loops) < 2:
        bm.free()
        raise RuntimeError(f"Expected >= 2 boundary loops after conditioning, found {len(loops)}.")
    loop_a, loop_b = _pick_interface_loops(loops)
    if len(loop_a) < 3 or len(loop_b) < 3:
        bm.free()
        raise RuntimeError(f"Invalid conditioned boundary loop lengths: {len(loop_a)} vs {len(loop_b)}.")
    c_a = _loop_centroid(loop_a)
    c_b = _loop_centroid(loop_b)

    # Record host faces directly touching loop_a (seed for exact BFS half-edge normal alignment!)
    host_seed_faces = list({f for v in loop_a for f in v.link_faces if f.is_valid})

    # Adaptive collar band radius (2%-5% default; widen up to 10% capped only to cover gap cleanly)
    eff_collar_frac = max(0.02, min(0.05, float(collar_width_frac)))
    loop_gap = (c_b - c_a).length
    collar_note = ""
    if loop_gap > eff_collar_frac * iface_diam * 0.85:
        eff_collar_frac = min(0.10, max(eff_collar_frac, (loop_gap / iface_diam) * 1.35))
        collar_note = f"Adaptively widened collar to {eff_collar_frac*100:.1f}% to cover interface gap {loop_gap:.4f}."
    collar_radius = eff_collar_frac * iface_diam

    # Snapshot coordinates using live BMVert object identity (immune to index renumbering!)
    seam_center = (c_a + c_b) * 0.5
    orig_protected_coords: dict[bmesh.types.BMVert, Vector] = {}
    orig_outside_coords: dict[bmesh.types.BMVert, Vector] = {}
    hard_locked_indices: set[int] = set()
    outside_check_dist = collar_radius * 2.5
    for v in bm.verts:
        if hard_boxes and _point_in_any_box(v.co, hard_boxes):
            orig_protected_coords[v] = v.co.copy()
            hard_locked_indices.add(v.index)
        elif (v.co - seam_center).length > outside_check_dist + iface_diam * 0.55:
            orig_outside_coords[v] = v.co.copy()

    seam_loop_vert_ids = {v.index for v in loop_a} | {v.index for v in loop_b}

    # Step C: Arc-length parametrization + CCW orientation + optimal cyclic phase alignment
    if _loop_orientation_sign(loop_a, c_a, n_hint) < 0:
        loop_a = list(reversed(loop_a))
    if _loop_orientation_sign(loop_b, c_b, n_hint) < 0:
        loop_b = list(reversed(loop_b))

    coords_a = [v.co.copy() for v in loop_a]
    coords_b = [v.co.copy() for v in loop_b]
    s_a, _ = _loop_arclength_params(coords_a)
    s_b, _ = _loop_arclength_params(coords_b)
    delta_s = _optimal_cyclic_shift(coords_a, s_a, coords_b, s_b, m_samples=64)
    # Rotate loop_b so index 0 aligns closest to delta_s
    start_b = min(range(len(s_b)), key=lambda i: min(abs(s_b[i] - delta_s), 1.0 - abs(s_b[i] - delta_s)))
    loop_b = loop_b[start_b:] + loop_b[:start_b]
    coords_b = [v.co.copy() for v in loop_b]
    s_b, _ = _loop_arclength_params(coords_b)

    # Boundary compatibility diagnostics in plane perpendicular to n_hint
    boundary_compat = _analyze_boundary_compatibility(coords_a, coords_b, c_a, c_b, n_hint)

    # Step D: Smooth multi-ring overshoot-clamped monotonic cubic Hermite transition loft
    tans_a = _estimate_loop_tangents(loop_a, n_hint, smooth_passes=5)
    tans_b = _estimate_loop_tangents(loop_b, -n_hint, smooth_passes=5)
    d_samples = [
        (_sample_closed_polyline(coords_a, s_a, k / 48.0) - _sample_closed_polyline(coords_b, s_b, k / 48.0)).length
        for k in range(48)
    ]
    d_mean = statistics.fmean(d_samples) if d_samples else loop_gap
    d_max = max(d_samples) if d_samples else loop_gap
    n_a, n_b = len(loop_a), len(loop_b)
    dens_ratio = max(n_a, n_b) / max(1, min(n_a, n_b))
    rings_by_dist = int(math.ceil(d_max / max(1e-5, l_target * 0.90)))
    rings_by_dens = int(math.ceil(math.log(max(1.01, dens_ratio), 1.32))) if dens_ratio > 1.32 else 1
    k_rings = max(4, min(14, max(rings_by_dist, rings_by_dens)))

    def _sample_vec_ring(vecs: list[Vector], sv: list[float], sq: float) -> Vector:
        v = _sample_closed_polyline(vecs, sv, sq)
        return v.normalized() if v.length > 1e-6 else n_hint.copy()

    # Build K-1 smooth interior rings with geometric vertex-count interpolation
    rings: list[tuple[list[bmesh.types.BMVert], list[float]]] = [(loop_a, s_a)]
    mid_verts: list[bmesh.types.BMVert] = []
    for r in range(1, k_rings):
        u = r / k_rings
        n_r = max(12, int(round(n_a * ((n_b / max(1, n_a)) ** u))))
        h00 = 2 * u * u * u - 3 * u * u + 1
        h10 = u * u * u - 2 * u * u + u
        h01 = -2 * u * u * u + 3 * u * u
        h11 = u * u * u - u * u
        r_verts: list[bmesh.types.BMVert] = []
        r_coords: list[Vector] = []
        for k in range(n_r):
            sq = k / n_r
            pa = _sample_closed_polyline(coords_a, s_a, sq)
            pb = _sample_closed_polyline(coords_b, s_b, sq)
            ta = _sample_vec_ring(tans_a, s_a, sq)
            tb = _sample_vec_ring(tans_b, s_b, sq)
            disp = pb - pa
            chord = disp.length
            disp_dir = disp.normalized() if chord > 1e-8 else n_hint
            dz = disp.dot(n_hint)
            dr = (disp - n_hint * dz).length
            rad_dom = dr / (dr + max(abs(dz), 1e-4))
            blend = 0.20 + 0.65 * rad_dom
            ta_eff = ta * (1.0 - blend) + disp_dir * blend
            ta_eff = ta_eff.normalized() if ta_eff.length > 1e-6 else disp_dir
            tb_eff = (-tb) * (1.0 - blend) + disp_dir * blend
            tb_eff = tb_eff.normalized() if tb_eff.length > 1e-6 else disp_dir
            m_scale = min(chord * 0.42, max(abs(dz) * 1.45, chord * 0.24))
            m_a = ta_eff * m_scale
            m_b = tb_eff * m_scale
            # Fritsch-Carlson monotonic axial clamp: prevents raised collar-lip overshoot
            if dz > 1e-6:
                max_az = dz * 1.15
                ma_z = m_a.dot(n_hint)
                mb_z = m_b.dot(n_hint)
                ma_z_clamped = max(0.0, min(max_az, ma_z))
                mb_z_clamped = max(0.0, min(max_az, mb_z))
                m_a = m_a + n_hint * (ma_z_clamped - ma_z)
                m_b = m_b + n_hint * (mb_z_clamped - mb_z)
            pos = pa * h00 + m_a * h10 + pb * h01 + m_b * h11
            mv = bm.verts.new(pos)
            r_verts.append(mv)
            r_coords.append(pos)
            mid_verts.append(mv)
        r_s, _ = _loop_arclength_params(r_coords)
        rings.append((r_verts, r_s))
    rings.append((loop_b, s_b))

    bridge_faces: list[bmesh.types.BMFace] = []
    for ri in range(len(rings) - 1):
        ra, sa_r = rings[ri]
        rb, sb_r = rings[ri + 1]
        bridge_faces.extend(_stitch_rings_arclength(bm, ra, sa_r, rb, sb_r))

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()

    # Step E: Quality-aware local edge flipping + localized Taubin smoothing + exact BFS normal alignment
    bridge_face_set = {f for f in bridge_faces if f.is_valid}
    flips_done = _flip_internal_bridge_edges(bm, bridge_face_set, passes=2)

    bridge_seed_ids = {v.index for f in bridge_face_set if f.is_valid for v in f.verts}
    mid_vert_ids = {v.index for v in mid_verts if v.is_valid}
    collar_weights = _collar_geodesic_weights(bm, mid_vert_ids, min(collar_radius, l_target * 3.5), hard_locked_indices)
    # Keep boundary loops slightly damped so junction holds exact shape while interior rings relax smoothly
    for vi in seam_loop_vert_ids:
        if vi in collar_weights:
            collar_weights[vi] *= 0.25
    # Strongly relax ONLY interior bridge ring vertices (zero effect on protected/outside-band geometry)
    bridge_only_weights = {vi: 1.0 for vi in mid_vert_ids if vi not in hard_locked_indices}
    _taubin_smooth_weighted(bm, bridge_only_weights, passes=max(6, min(12, int(taubin_iterations) + 5)))
    _taubin_smooth_weighted(bm, collar_weights, passes=max(2, min(6, int(taubin_iterations) + 1)))

    # Exact half-edge topological normal alignment seeded from host faces adjacent to loop_a
    bm.normal_update()
    normals_flipped, inconsistent_edges = _align_bridge_normals_bfs(bridge_face_set, host_seed_faces, seam_center, n_hint)
    bm.normal_update()
    bridge_faces = [f for f in bridge_face_set if f.is_valid]

    # Persist vertex groups for transparency / future refinement
    vg_collar = merged_obj.vertex_groups.new(name=f"Forge3D_Collar_{component_label}")
    vg_lock = merged_obj.vertex_groups.new(name=f"Forge3D_Lock_{component_label}")
    bm.to_mesh(merged_obj.data)
    for vi, w in collar_weights.items():
        if w > 1e-4:
            vg_collar.add([vi], float(w), "REPLACE")
    for vi in hard_locked_indices:
        vg_lock.add([vi], 1.0, "REPLACE")
    merged_obj.data.update()

    # ------------------------------------------------------------------
    # Step F: Execute ALL 13 Strict Mandatory Safety Checks
    # (NEVER downgrade threshold breaches to warning; NEVER coerce unverified -> passed!)
    # ------------------------------------------------------------------
    checks: list[dict[str, Any]] = []
    # 1. new_open_boundaries
    all_open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    seam_vert_scope = seam_loop_vert_ids | bridge_seed_ids
    seam_open_edges = [
        e for e in all_open_edges
        if e.verts[0].index in seam_vert_scope and e.verts[1].index in seam_vert_scope
    ]
    checks.append({
        "name": "new_open_boundaries",
        "status": "passed" if len(seam_open_edges) == 0 else "failed",
        "value": len(seam_open_edges),
        "threshold": "== 0",
        "detail": (
            f"Open seam/bridge boundary edges after stitch: {len(seam_open_edges)} "
            f"(total open edges across entire mesh incl. pre-existing: {len(all_open_edges)})"
        ),
    })
    # 2. non_manifold_geometry
    nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
    checks.append({
        "name": "non_manifold_geometry",
        "status": "passed" if len(nm_edges) == 0 else "failed",
        "value": len(nm_edges),
        "threshold": "== 0",
        "detail": f"Non-manifold (>2 face) edges: {len(nm_edges)}",
    })
    # 3. localized self_intersections (broad-phase BVHTree + exact narrow-phase triangle-triangle!)
    collar_face_list = [f for f in bm.faces if any(v.index in bridge_seed_ids for v in f.verts)]
    bvh_candidates = 0
    confirmed_new_si = 0
    intersecting_faces: set[bmesh.types.BMFace] = set()
    if 0 < len(collar_face_list) <= 40000:
        idx_map: dict[int, int] = {}
        sub_v: list[Vector] = []
        sub_p: list[tuple[int, ...]] = []
        for f in collar_face_list:
            poly = []
            for v in f.verts:
                ni = idx_map.get(v.index)
                if ni is None:
                    ni = len(sub_v)
                    idx_map[v.index] = ni
                    sub_v.append(v.co.copy())
                poly.append(ni)
            sub_p.append(tuple(poly))
        cbvh = BVHTree.FromPolygons(sub_v, sub_p, all_triangles=False)
        pairs = cbvh.overlap(cbvh)
        for i0, i1 in pairs:
            if i0 >= i1:
                continue
            if not set(sub_p[i0]).isdisjoint(sub_p[i1]):
                continue
            bvh_candidates += 1
            f0, f1 = collar_face_list[i0], collar_face_list[i1]
            # Only test pairs where at least one face belongs to the new bridge ribbon
            if (f0 not in bridge_face_set) and (f1 not in bridge_face_set):
                continue
            if len(f0.verts) == 3 and len(f1.verts) == 3:
                if _tri_tri_intersect_narrow(
                    f0.verts[0].co, f0.verts[1].co, f0.verts[2].co,
                    f1.verts[0].co, f1.verts[1].co, f1.verts[2].co,
                ):
                    confirmed_new_si += 1
                    intersecting_faces.add(f0)
                    intersecting_faces.add(f1)
        checks.append({
            "name": "self_intersections",
            "status": "passed" if confirmed_new_si == 0 else "failed",
            "value": confirmed_new_si,
            "threshold": "== 0 confirmed new intersections",
            "detail": (
                f"Checked {len(collar_face_list)} collar faces: {bvh_candidates} broad-phase BVH pairs, "
                f"{confirmed_new_si} confirmed narrow-phase interior intersections involving bridge faces."
            ),
        })
    else:
        checks.append({
            "name": "self_intersections",
            "status": "unverified",
            "value": len(collar_face_list),
            "threshold": "collar faces <= 40,000",
            "detail": "Collar face count exceeded localized BVH cap; explicitly marked unverified.",
        })
    # 4. component_collisions
    checks.append({
        "name": "component_collisions",
        "status": collision_status,
        "value": round(signed_axial_sep_post, 5),
        "threshold": "non-crossing rim (auto-recede <= 12% diam)",
        "detail": collision_detail,
    })
    # 5. inverted_normals (exact half-edge topological consistency across bridge!)
    checks.append({
        "name": "inverted_normals",
        "status": "passed" if inconsistent_edges == 0 else "failed",
        "value": inconsistent_edges,
        "threshold": "== 0 topologically inconsistent edges",
        "detail": (
            f"BFS half-edge alignment flipped {normals_flipped} bridge faces; "
            f"remaining inconsistent manifold edges touching bridge = {inconsistent_edges}/{len(bridge_faces)} faces."
        ),
    })
    # 6. degenerate_triangles
    deg_cnt = sum(1 for f in bridge_faces if f.is_valid and f.calc_area() < 1e-11)
    checks.append({
        "name": "degenerate_triangles",
        "status": "passed" if deg_cnt == 0 else "failed",
        "value": deg_cnt,
        "threshold": "== 0 on bridge ribbon",
        "detail": f"Zero-area triangles in bridge ribbon: {deg_cnt}",
    })
    # 7. sliver_triangles (<=5% passed, 5-12% warning, >12% failed)
    sliver_set: set[bmesh.types.BMFace] = set()
    moderate_set: set[bmesh.types.BMFace] = set()
    max_stretch = 1.0
    ar_hist = {"ar_le_5": 0, "ar_5_to_16": 0, "ar_gt_16": 0}
    for f in bridge_faces:
        if not f.is_valid:
            continue
        lens = [e.calc_length() for e in f.edges]
        if not lens or min(lens) < 1e-9:
            sliver_set.add(f)
            ar_hist["ar_gt_16"] += 1
            continue
        ar = max(lens) / min(lens)
        if ar > max_stretch:
            max_stretch = ar
        if ar > 16.0:
            sliver_set.add(f)
            ar_hist["ar_gt_16"] += 1
        elif ar > 5.0:
            moderate_set.add(f)
            ar_hist["ar_5_to_16"] += 1
        else:
            ar_hist["ar_le_5"] += 1
    sliver_ratio = len(sliver_set) / max(1, len(bridge_faces))
    sliver_status = "passed" if sliver_ratio <= 0.05 else ("warning" if sliver_ratio <= 0.12 else "failed")
    checks.append({
        "name": "sliver_triangles",
        "status": sliver_status,
        "value": f"{len(sliver_set)}/{len(bridge_faces)} ({sliver_ratio*100:.1f}%)",
        "threshold": "<= 5% pass · <= 12% warn · > 12% fail",
        "detail": f"Bridge AR<=5: {ar_hist['ar_le_5']}, 5<AR<=16: {ar_hist['ar_5_to_16']}, AR>16: {ar_hist['ar_gt_16']}",
    })
    # 8. excessive_edge_stretching (<=16 pass, 16-28 warn, >28 fail)
    stretch_status = "passed" if max_stretch <= 16.0 else ("warning" if max_stretch <= 28.0 else "failed")
    checks.append({
        "name": "excessive_edge_stretching",
        "status": stretch_status,
        "value": round(max_stretch, 2),
        "threshold": "<= 16 pass · <= 28 warn · > 28 fail",
        "detail": f"Max triangle edge ratio across {len(bridge_faces)} bridge faces: {max_stretch:.2f}",
    })
    # 9. surface_discontinuities (internal bridge dihedral vs junction dihedral)
    max_internal_deg = 0.0
    max_junction_deg = 0.0
    seen_de: set[bmesh.types.BMEdge] = set()
    for f in bridge_faces:
        if not f.is_valid:
            continue
        for e in f.edges:
            if e in seen_de or len(e.link_faces) != 2:
                continue
            seen_de.add(e)
            try:
                ang = math.degrees(e.calc_face_angle(0.0))
                if e.link_faces[0] in bridge_face_set and e.link_faces[1] in bridge_face_set:
                    if ang > max_internal_deg:
                        max_internal_deg = ang
                else:
                    if ang > max_junction_deg:
                        max_junction_deg = ang
            except Exception:
                pass
    disc_status = "passed" if max_internal_deg <= 75.0 else ("warning" if max_internal_deg <= 115.0 else "failed")
    checks.append({
        "name": "surface_discontinuities",
        "status": disc_status,
        "value": round(max_internal_deg, 1),
        "threshold": "<= 75 deg pass · <= 115 deg warn · > 115 deg fail (bridge internal)",
        "detail": (
            f"Max internal bridge dihedral: {max_internal_deg:.1f} deg; "
            f"max bridge-to-host/cand junction dihedral: {max_junction_deg:.1f} deg."
        ),
    })
    # 10. protected_region_displacement
    max_prot_disp = 0.0
    for v, orig_co in orig_protected_coords.items():
        if v.is_valid:
            d = (v.co - orig_co).length
            if d > max_prot_disp:
                max_prot_disp = d
    checks.append({
        "name": "protected_region_displacement",
        "status": "passed" if max_prot_disp <= 1e-5 else "failed",
        "value": round(max_prot_disp, 6),
        "threshold": "<= 1e-5",
        "detail": f"Checked {len(orig_protected_coords):,} protected vertices; max displacement = {max_prot_disp:.6f}",
    })
    # 11. outside_band_invariance
    max_out_disp = 0.0
    for v, orig_co in orig_outside_coords.items():
        if v.is_valid:
            d = (v.co - orig_co).length
            if d > max_out_disp:
                max_out_disp = d
    checks.append({
        "name": "outside_band_invariance",
        "status": "passed" if max_out_disp <= 1e-5 else "failed",
        "value": round(max_out_disp, 6),
        "threshold": "<= 1e-5",
        "detail": f"Checked {len(orig_outside_coords):,} vertices outside collar band; max displacement = {max_out_disp:.6f}",
    })
    # 12. attachment_scale_and_alignment
    scl_used = float(xf_mat.to_scale()[0])
    lo_s, hi_s = expected_scale_range
    scale_ok = lo_s <= scl_used <= hi_s
    checks.append({
        "name": "attachment_scale_and_alignment",
        "status": "passed" if scale_ok else "failed",
        "value": round(scl_used, 4),
        "threshold": f"[{lo_s}, {hi_s}]",
        "detail": f"Applied uniform scale={scl_used:.4f}; anatomy/proportion still requires visual review.",
    })
    # 13. component_detail_preservation
    checks.append({
        "name": "component_detail_preservation",
        "status": "passed" if max_out_disp <= 1e-5 else "failed",
        "value": f"collar={eff_collar_frac*100:.1f}%",
        "threshold": "no global remesh/smooth",
        "detail": "Zero global voxel remesh or decimation applied; all face/horn/scale detail outside collar preserved verbatim.",
    })

    # Export main GLB + diagnostic quality/bridge-only GLBs
    exported = ""
    diag_glb = ""
    bridge_only_glb = ""
    if output_glb_path:
        _export_single_object_glb(merged_obj, output_glb_path, export_normals=export_normals)
        exported = str(Path(output_glb_path).resolve())
        p_out = Path(output_glb_path).resolve()
        diag_glb = str(p_out.with_name(p_out.stem + "_seam_diag.glb"))
        bridge_only_glb = str(p_out.with_name(p_out.stem + "_bridge_only.glb"))
        _export_seam_diagnostic_glbs(
            bm, bridge_face_set, sliver_set, moderate_set, intersecting_faces,
            diag_glb, bridge_only_glb, export_normals=False,
        )

    total_v = len(bm.verts)
    total_f = len(bm.faces)
    bm.free()

    n_pass = sum(1 for c in checks if c["status"] == "passed")
    n_warn = sum(1 for c in checks if c["status"] == "warning")
    n_fail = sum(1 for c in checks if c["status"] == "failed")
    n_unv = sum(1 for c in checks if c["status"] == "unverified")
    if n_fail > 0:
        overall_status = "failed"
        overall_passed = False
    elif n_unv > 0:
        overall_status = "unverified"
        overall_passed = False
    elif n_warn > 0:
        overall_status = "passed_with_warnings"
        overall_passed = True
    else:
        overall_status = "passed"
        overall_passed = True

    common_ratio = round(
        max(int(host_bd["boundary_vertex_count"]), int(cand_bd["boundary_vertex_count"]))
        / max(1, min(int(host_bd["boundary_vertex_count"]), int(cand_bd["boundary_vertex_count"]))),
        3,
    )

    return {
        "output_glb_path": exported,
        "safety_report": {
            "overall_passed": overall_passed,
            "overall_status": overall_status,
            "has_unverified": n_unv > 0,
            "passed_count": n_pass,
            "warning_count": n_warn,
            "failed_count": n_fail,
            "unverified_count": n_unv,
            "total_count": len(checks),
            "checks": checks,
            "measured_boundary_host": host_bd,
            "measured_boundary_candidate": cand_bd,
            "common_coord_boundary_ratio": common_ratio,
            "collar_width_frac_used": round(eff_collar_frac, 4),
            "collar_exception_note": collar_note,
            "assembled_vertex_count": total_v,
            "assembled_face_count": total_f,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "diagnostic_summary": {
                "signed_axial_separation_raw": round(signed_axial_sep_raw, 5),
                "signed_axial_separation_post": round(signed_axial_sep_post, 5),
                "receded_rim_faces": receded_faces_count,
                "conditioned_host_collapse_split": [col_a, spl_a],
                "conditioned_cand_collapse_split": [col_b, spl_b],
                "conditioned_loop_counts": [n_a, n_b],
                "l_target": round(l_target, 5),
                "k_rings": k_rings,
                "cyclic_shift_s": round(delta_s, 4),
                "edge_flips": flips_done,
                "normals_flipped_bfs": normals_flipped,
                "bvh_broad_phase_pairs": bvh_candidates,
                "confirmed_new_intersections": confirmed_new_si,
                "ar_histogram": ar_hist,
                "max_internal_bridge_dihedral_deg": round(max_internal_deg, 1),
                "max_junction_dihedral_deg": round(max_junction_deg, 1),
                "boundary_compatibility": boundary_compat,
                "diag_glb_path": diag_glb,
                "bridge_only_glb_path": bridge_only_glb,
            },
        },
        "bridge_face_count": len(bridge_faces),
        "mid_ring_used": k_rings > 1,
    }
