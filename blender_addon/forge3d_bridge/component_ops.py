"""Milestone 4.5A universal non-destructive region selection, extraction & interface analysis.

STRICT RULE: Must import ONLY Python stdlib, bpy, bmesh, and mathutils (zero third-party pip packages).

Provides 3 allowlisted headless operations:
  1. preview_region_selection   - non-destructive partition preview + optional color-coded GLB
  2. extract_component_region   - non-destructive split exporting extracted component & trimmed base
                                  while preserving source normal-attribute contract (no inflation)
  3. analyze_component_interface - cross-sectional pedestal vs neck/interface detection,
                                  connected-component floater audit, and measured boundary loop density
"""

from __future__ import annotations

import heapq
import math
import statistics
from collections import deque
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .deform_ops import _build_quantized_graph_bmesh, _quantized_key, _scene_bounds_and_diag
from .geometry_ops import ensure_object_mode
from .repair_ops import _normalize_protected_boxes, _point_in_aabb, _target_mesh_objects, _world_aabb


def _normalize_vec(raw: list[float] | tuple[float, ...] | None, fallback: tuple[float, float, float]) -> Vector:
    if not raw or len(raw) != 3:
        return Vector(fallback)
    v = Vector((float(raw[0]), float(raw[1]), float(raw[2])))
    if v.length < 1e-8:
        return Vector(fallback)
    return v.normalized()


def _plane_local_basis(normal: Vector) -> tuple[Vector, Vector, Vector]:
    n = normal.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    v = n.cross(ref)
    if v.length < 1e-8:
        v = Vector((0.0, 1.0, 0.0))
    v.normalize()
    u = v.cross(n).normalized()
    return u, v, n


def _point_in_any_box(pt: Vector, boxes: list[tuple[Vector, Vector]], pad: float = 0.0) -> bool:
    px, py, pz = pt.x, pt.y, pt.z
    for bmin, bmax in boxes:
        if (
            bmin.x - pad <= px <= bmax.x + pad
            and bmin.y - pad <= py <= bmax.y + pad
            and bmin.z - pad <= pz <= bmax.z + pad
        ):
            return True
    return False


def _extract_aabb_list(raw_items: list[Any] | None) -> list[tuple[Vector, Vector]]:
    """Accept either [[[x,y,z],[x,y,z]], ...] or [{'min':[...],'max':[...]}, ...]."""
    if not raw_items:
        return []
    normalized: list[list[list[float]]] = []
    for item in raw_items:
        if isinstance(item, dict):
            bmin = item.get("min") or item.get("bmin")
            bmax = item.get("max") or item.get("bmax")
            if bmin and bmax and len(bmin) == 3 and len(bmax) == 3:
                normalized.append([[float(x) for x in bmin], [float(x) for x in bmax]])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if len(item[0]) == 3 and len(item[1]) == 3:
                normalized.append([[float(x) for x in item[0]], [float(x) for x in item[1]]])
    return _normalize_protected_boxes(normalized)


def _mesh_to_bmesh_world_ready(obj: bpy.types.Object) -> bmesh.types.BMesh:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return bm


def _build_face_island_indices(bm: bmesh.types.BMesh, face_subset: set[int]) -> list[list[int]]:
    """Group a subset of face indices into edge-connected islands."""
    visited: set[int] = set()
    islands: list[list[int]] = []
    bm.faces.ensure_lookup_table()
    for fidx in face_subset:
        if fidx in visited:
            continue
        comp: list[int] = []
        q: deque[int] = deque([fidx])
        visited.add(fidx)
        while q:
            cur = q.popleft()
            comp.append(cur)
            face = bm.faces[cur]
            for e in face.edges:
                for lf in e.link_faces:
                    li = lf.index
                    if li in face_subset and li not in visited:
                        visited.add(li)
                        q.append(li)
        islands.append(comp)
    return islands


def _filter_primary_island(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    selected: set[int],
    anchor_pt: Vector,
    seed_pts: list[Vector],
) -> set[int]:
    """Keep only the primary face island touching seed_pts or closest to anchor_pt."""
    if len(selected) <= 1:
        return selected
    islands = _build_face_island_indices(bm, selected)
    if len(islands) <= 1:
        return selected

    targets = seed_pts if seed_pts else [anchor_pt]
    best_idx = 0
    best_score = float("inf")
    for i, isl in enumerate(islands):
        # Compute min distance from island centroid/samples to targets, preferring large islands near anchor
        step = max(1, len(isl) // 128)
        min_d = float("inf")
        for fi in isl[::step]:
            wc = mw @ bm.faces[fi].calc_center_median()
            for tp in targets:
                d = (wc - tp).length
                if d < min_d:
                    min_d = d
        # Tie-break slightly in favor of larger connected island
        score = min_d - 0.0005 * math.log1p(len(isl))
        if score < best_score:
            best_score = score
            best_idx = i
    return set(islands[best_idx])


def _bisect_subset_faces(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    plane_co_world: Vector,
    plane_no_world: Vector,
    protected_boxes: list[tuple[Vector, Vector]],
    local_bounds: tuple[Vector, Vector] | None = None,
    basis_inv: Matrix | None = None,
) -> int:
    """Bisect only unlocked faces straddling the given world plane (and optional local bounds)."""
    mw_inv = mw.inverted_safe()
    plane_co_local = mw_inv @ plane_co_world
    plane_no_local = (mw_inv.to_3x3().transposed().inverted_safe() @ plane_no_world)
    if plane_no_local.length < 1e-8:
        return 0
    plane_no_local.normalize()

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    geom_verts: set[bmesh.types.BMVert] = set()
    geom_edges: set[bmesh.types.BMEdge] = set()
    geom_faces: list[bmesh.types.BMFace] = []
    eps = 1e-6

    for f in bm.faces:
        wc = mw @ f.calc_center_median()
        if protected_boxes and _point_in_any_box(wc, protected_boxes):
            continue
        if local_bounds is not None and basis_inv is not None:
            lb_min, lb_max = local_bounds
            lp = basis_inv @ (wc - plane_co_world)
            if not (lb_min.x <= lp.x <= lb_max.x and lb_min.y <= lp.y <= lb_max.y and lb_min.z <= lp.z <= lb_max.z):
                continue
        # Only bisect faces that actually straddle the plane (huge speedup on 1.5M-tri meshes!)
        has_pos = False
        has_neg = False
        for v in f.verts:
            d = (v.co - plane_co_local).dot(plane_no_local)
            if d > eps:
                has_pos = True
            elif d < -eps:
                has_neg = True
            if has_pos and has_neg:
                break
        if has_pos and has_neg:
            geom_faces.append(f)
            for v in f.verts:
                geom_verts.add(v)
            for e in f.edges:
                geom_edges.add(e)

    if not geom_faces:
        return 0

    bmesh.ops.bisect_plane(
        bm,
        geom=list(geom_verts) + list(geom_edges) + geom_faces,
        dist=1e-6,
        plane_co=plane_co_local,
        plane_no=plane_no_local,
        use_snap_center=False,
        clear_outer=False,
        clear_inner=False,
    )
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    bm.verts.index_update()
    bm.edges.index_update()
    return len(geom_faces)


def _audit_connected_components_bm(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    scene_diag: float,
    max_entries: int = 40,
) -> list[dict[str, Any]]:
    """Audit quantized connected islands conservatively so intentional details are never blindly deleted."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    if len(bm.faces) == 0:
        return []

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

    # Weld coincident glTF corner splits by quantized local coordinate before grouping faces
    key_first: dict[tuple[int, int, int], int] = {}
    for v in bm.verts:
        k = _quantized_key(v.co, eps)
        prev = key_first.get(k)
        if prev is None:
            key_first[k] = v.index
        else:
            union(prev, v.index)

    for f in bm.faces:
        vs = f.verts
        if len(vs) >= 2:
            v0 = vs[0].index
            for v in vs[1:]:
                union(v0, v.index)

    comp_data: dict[int, dict[str, Any]] = {}
    total_area = 0.0
    total_faces = len(bm.faces)

    for f in bm.faces:
        r = find(f.verts[0].index)
        d = comp_data.get(r)
        area = float(f.calc_area())
        total_area += area
        wc = mw @ f.calc_center_median()
        if d is None:
            comp_data[r] = {
                "faces": 1,
                "area": area,
                "vset": set(),
                "min": [wc.x, wc.y, wc.z],
                "max": [wc.x, wc.y, wc.z],
                "csum": [wc.x, wc.y, wc.z],
            }
            d = comp_data[r]
        else:
            d["faces"] += 1
            d["area"] += area
            d["min"][0] = min(d["min"][0], wc.x)
            d["min"][1] = min(d["min"][1], wc.y)
            d["min"][2] = min(d["min"][2], wc.z)
            d["max"][0] = max(d["max"][0], wc.x)
            d["max"][1] = max(d["max"][1], wc.y)
            d["max"][2] = max(d["max"][2], wc.z)
            d["csum"][0] += wc.x
            d["csum"][1] += wc.y
            d["csum"][2] += wc.z
        for v in f.verts:
            d["vset"].add(v.index)

    # Sort descending by face count
    ordered = sorted(comp_data.values(), key=lambda x: (-x["faces"], -x["area"]))
    total_area = max(total_area, 1e-12)
    diag = max(scene_diag, 1e-6)
    g_min = ordered[0]["min"]
    g_max = ordered[0]["max"]
    g_z_span = max(g_max[2] - g_min[2], 1e-5)

    out: list[dict[str, Any]] = []
    for idx, cd in enumerate(ordered[:max_entries]):
        fc = int(cd["faces"])
        vc = len(cd["vset"])
        area_ratio = float(cd["area"] / total_area)
        face_ratio = float(fc / max(1, total_faces))
        span = math.sqrt(
            (cd["max"][0] - cd["min"][0]) ** 2
            + (cd["max"][1] - cd["min"][1]) ** 2
            + (cd["max"][2] - cd["min"][2]) ** 2
        )
        span_ratio = float(span / diag)
        cx = cd["csum"][0] / fc
        cy = cd["csum"][1] / fc
        cz = cd["csum"][2] / fc
        z_pct = (cz - g_min[2]) / g_z_span
        side = "center" if abs(cx) < 0.08 * diag else ("left(+X)" if cx > 0 else "right(-X)")
        band = "lower" if z_pct < 0.30 else ("upper" if z_pct > 0.70 else "mid")
        if idx == 0:
            action = "keep_primary"
        elif area_ratio < 0.0005 and face_ratio < 0.002 and span_ratio < 0.03:
            action = "candidate_micro_speck"
        else:
            action = "inspect_detail"
        out.append(
            {
                "component_index": idx,
                "vertex_count": vc,
                "face_count": fc,
                "area_ratio": round(area_ratio, 6),
                "span_ratio": round(span_ratio, 5),
                "bbox_blender": [
                    [round(v, 5) for v in cd["min"]],
                    [round(v, 5) for v in cd["max"]],
                ],
                "centroid_blender": [round(cx, 5), round(cy, 5), round(cz, 5)],
                "location_hint": f"{band} {side} (z={z_pct * 100:.0f}%)",
                "recommended_action": action,
            }
        )
    return out


def _measure_boundary_loops_bm(bm: bmesh.types.BMesh, mw: Matrix) -> dict[str, Any]:
    """Measure exact boundary loops, edge density, and Newell interface normal/radius."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    bd_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if not bd_edges:
        return {
            "boundary_loop_count": 0,
            "boundary_edge_count": 0,
            "boundary_vertex_count": 0,
            "edge_length_mean": 0.0,
            "edge_length_median": 0.0,
            "edge_length_min": 0.0,
            "edge_length_max": 0.0,
            "interface_centroid_blender": [0.0, 0.0, 0.0],
            "interface_normal_blender": [0.0, 0.0, 1.0],
            "interface_radius": 0.0,
            "interface_diameter": 0.0,
            "total_vertex_count": len(bm.verts),
            "total_face_count": len(bm.faces),
        }

    edge_lengths: list[float] = []
    bd_verts_set: set[int] = set()
    vert_adj: dict[int, list[int]] = {}
    for e in bd_edges:
        v0, v1 = e.verts[0], e.verts[1]
        p0, p1 = mw @ v0.co, mw @ v1.co
        edge_lengths.append((p1 - p0).length)
        i0, i1 = v0.index, v1.index
        bd_verts_set.add(i0)
        bd_verts_set.add(i1)
        vert_adj.setdefault(i0, []).append(i1)
        vert_adj.setdefault(i1, []).append(i0)

    # Walk connected boundary loops
    visited_v: set[int] = set()
    loops: list[list[int]] = []
    for sv in bd_verts_set:
        if sv in visited_v:
            continue
        comp: list[int] = []
        q: deque[int] = deque([sv])
        visited_v.add(sv)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in vert_adj.get(cur, ()):
                if nb not in visited_v:
                    visited_v.add(nb)
                    q.append(nb)
        loops.append(comp)

    # Primary loop (largest) determines centroid/radius/normal
    main_loop = max(loops, key=len)
    pts = [mw @ bm.verts[vi].co for vi in main_loop]
    centroid = sum(pts, Vector((0.0, 0.0, 0.0))) / max(1, len(pts))
    radii = [(p - centroid).length for p in pts]
    radius = float(statistics.median(radii)) if radii else 0.0

    # Estimate normal via cross-products around centroid (fallback +Z)
    normal_acc = Vector((0.0, 0.0, 0.0))
    if len(pts) >= 3:
        # Sort roughly by angle around Z/mean axis for stable Newell normal? Instead sum edge pairs
        bd_edge_main = [e for e in bd_edges if e.verts[0].index in set(main_loop)]
        for e in bd_edge_main:
            a = (mw @ e.verts[0].co) - centroid
            b = (mw @ e.verts[1].co) - centroid
            normal_acc += a.cross(b)
    if normal_acc.length < 1e-8:
        normal_acc = Vector((0.0, 0.0, 1.0))
    else:
        normal_acc.normalize()

    return {
        "boundary_loop_count": len(loops),
        "boundary_edge_count": len(bd_edges),
        "boundary_vertex_count": len(bd_verts_set),
        "edge_length_mean": round(float(statistics.fmean(edge_lengths)), 6),
        "edge_length_median": round(float(statistics.median(edge_lengths)), 6),
        "edge_length_min": round(float(min(edge_lengths)), 6),
        "edge_length_max": round(float(max(edge_lengths)), 6),
        "interface_centroid_blender": [round(float(centroid.x), 5), round(float(centroid.y), 5), round(float(centroid.z), 5)],
        "interface_normal_blender": [round(float(normal_acc.x), 5), round(float(normal_acc.y), 5), round(float(normal_acc.z), 5)],
        "interface_radius": round(radius, 5),
        "interface_diameter": round(radius * 2.0, 5),
        "total_vertex_count": len(bm.verts),
        "total_face_count": len(bm.faces),
    }


def _partition_bmesh_by_spec(
    obj: bpy.types.Object,
    cut_spec: dict[str, Any],
    scene_diag: float,
    *,
    do_bisect: bool = True,
) -> tuple[bmesh.types.BMesh, set[int], set[int], set[int], dict[str, Any]]:
    """Partition an object's BMesh into (selected_faces, base_faces, protected_faces)."""
    mode = str(cut_spec.get("selection_mode", "oriented_plane")).lower()
    flip = bool(cut_spec.get("flip_side", False))
    keep_primary = bool(cut_spec.get("keep_primary_island_only", True))
    protected_boxes = _extract_aabb_list(cut_spec.get("protected_aabbs"))
    exclusion_boxes = _extract_aabb_list(cut_spec.get("exclusion_aabbs"))
    hard_boxes = protected_boxes + exclusion_boxes
    seed_pts = [
        Vector((float(p[0]), float(p[1]), float(p[2])))
        for p in (cut_spec.get("seed_points") or [])
        if len(p) == 3
    ]

    mw = obj.matrix_world.copy()
    bm = _mesh_to_bmesh_world_ready(obj)
    bm.faces.index_update()
    bisect_count = 0

    plane_origin = Vector(tuple(float(x) for x in (cut_spec.get("plane_origin") or [0.0, 0.0, 0.0])))
    plane_normal = _normalize_vec(cut_spec.get("plane_normal"), (0.0, 0.0, 1.0))
    if flip:
        plane_normal = -plane_normal
    socket_origin = plane_origin.copy()
    socket_normal = plane_normal.copy()

    if mode == "oriented_plane":
        u, v, n = _plane_local_basis(plane_normal)
        basis = Matrix(((u.x, v.x, n.x), (u.y, v.y, n.y), (u.z, v.z, n.z)))
        basis_inv = basis.inverted_safe()
        lb_min_raw = cut_spec.get("bounds_local_min")
        lb_max_raw = cut_spec.get("bounds_local_max")
        local_bounds = None
        if lb_min_raw and lb_max_raw and len(lb_min_raw) == 3 and len(lb_max_raw) == 3:
            p0 = Vector(tuple(float(x) for x in lb_min_raw))
            p1 = Vector(tuple(float(x) for x in lb_max_raw))
            local_bounds = (
                Vector((min(p0.x, p1.x), min(p0.y, p1.y), min(p0.z, p1.z))),
                Vector((max(p0.x, p1.x), max(p0.y, p1.y), max(p0.z, p1.z))),
            )

        if do_bisect:
            bisect_count = _bisect_subset_faces(
                bm, mw, plane_origin, plane_normal, hard_boxes, local_bounds, basis_inv
            )

        protected_faces: set[int] = set()
        selected_faces: set[int] = set()
        base_faces: set[int] = set()
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            if hard_boxes and _point_in_any_box(wc, hard_boxes):
                protected_faces.add(f.index)
                base_faces.add(f.index)
                continue
            delta = wc - plane_origin
            if local_bounds is not None:
                lb_min, lb_max = local_bounds
                lp = basis_inv @ delta
                if not (lb_min.x <= lp.x <= lb_max.x and lb_min.y <= lp.y <= lb_max.y and lb_min.z <= lp.z <= lb_max.z):
                    base_faces.add(f.index)
                    continue
            if delta.dot(plane_normal) >= 0.0:
                selected_faces.add(f.index)
            else:
                base_faces.add(f.index)

        if keep_primary and selected_faces:
            kept = _filter_primary_island(bm, mw, selected_faces, plane_origin, seed_pts)
            dropped = selected_faces - kept
            selected_faces = kept
            base_faces |= dropped

    elif mode == "oriented_box":
        center = Vector(tuple(float(x) for x in (cut_spec.get("box_center") or [0.0, 0.0, 0.0])))
        extents = cut_spec.get("box_extents") or [0.5, 0.5, 0.5]
        hx, hy, hz = [max(0.005, float(e) * 0.5) for e in extents]
        eul_raw = cut_spec.get("box_rotation_euler_deg") or [0.0, 0.0, 0.0]
        rot = Euler((math.radians(float(eul_raw[0])), math.radians(float(eul_raw[1])), math.radians(float(eul_raw[2]))), "XYZ").to_matrix()
        rot_inv = rot.inverted_safe()
        bisect_box = bool(cut_spec.get("bisect_box_faces", True))

        if do_bisect and bisect_box:
            axes = [
                (rot @ Vector((1.0, 0.0, 0.0)), hx),
                (rot @ Vector((0.0, 1.0, 0.0)), hy),
                (rot @ Vector((0.0, 0.0, 1.0)), hz),
            ]
            # Bisect slightly padded bounds for each axis
            for axis_vec, half_len in axes:
                for sign in (-1.0, 1.0):
                    p_co = center + axis_vec * (sign * half_len)
                    bisect_count += _bisect_subset_faces(bm, mw, p_co, axis_vec * sign, hard_boxes)

        protected_faces = set()
        selected_faces = set()
        base_faces = set()
        tol = 1e-5
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            if hard_boxes and _point_in_any_box(wc, hard_boxes):
                protected_faces.add(f.index)
                base_faces.add(f.index)
                continue
            lp = rot_inv @ (wc - center)
            inside = (abs(lp.x) <= hx + tol) and (abs(lp.y) <= hy + tol) and (abs(lp.z) <= hz + tol)
            if flip:
                inside = not inside
            if inside:
                selected_faces.add(f.index)
            else:
                base_faces.add(f.index)

        if keep_primary and selected_faces and not flip:
            kept = _filter_primary_island(bm, mw, selected_faces, center, seed_pts)
            base_faces |= (selected_faces - kept)
            selected_faces = kept

        socket_origin = center.copy()
        socket_normal = (rot @ Vector((0.0, -1.0, 0.0))).normalized() if not flip else (rot @ Vector((0.0, 1.0, 0.0))).normalized()

    elif mode == "geodesic_seed_radius":
        radius_world = max(1e-4, float(cut_spec.get("geodesic_radius_ratio", 0.14)) * max(scene_diag, 1e-4))
        seeds_w = seed_pts if seed_pts else [plane_origin]
        eps = max(1e-6, scene_diag * 1e-5)
        vert_keys, _k2v, key_wpos, adj = _build_quantized_graph_bmesh(bm, mw, eps=eps)

        # Pick nearest seed key for each seed point
        dist: dict[tuple[int, int, int], float] = {}
        heap: list[tuple[float, tuple[int, int, int]]] = []
        for sp in seeds_w:
            best_k = None
            best_d = float("inf")
            for k, wp in key_wpos.items():
                if hard_boxes and _point_in_any_box(wp, hard_boxes):
                    continue
                d = (wp - sp).length
                if d < best_d:
                    best_d = d
                    best_k = k
            if best_k is not None:
                dist[best_k] = 0.0
                heapq.heappush(heap, (0.0, best_k))

        while heap:
            cd, ck = heapq.heappop(heap)
            if cd > dist.get(ck, float("inf")) + 1e-12:
                continue
            for nk, elen in adj.get(ck, ()):
                nd = cd + elen
                if nd > radius_world:
                    continue
                if hard_boxes and _point_in_any_box(key_wpos[nk], hard_boxes):
                    continue
                if nd < dist.get(nk, float("inf")):
                    dist[nk] = nd
                    heapq.heappush(heap, (nd, nk))

        selected_keys = set(dist.keys())
        protected_faces = set()
        selected_faces = set()
        base_faces = set()
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            if hard_boxes and _point_in_any_box(wc, hard_boxes):
                protected_faces.add(f.index)
                base_faces.add(f.index)
                continue
            hit = any(vert_keys[v.index] in selected_keys for v in f.verts)
            if flip:
                hit = not hit
            if hit:
                selected_faces.add(f.index)
            else:
                base_faces.add(f.index)
        socket_origin = seeds_w[0].copy()

    elif mode == "connected_component":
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

        comp_faces: dict[int, list[int]] = {}
        for f in bm.faces:
            comp_faces.setdefault(find(f.verts[0].index), []).append(f.index)
        ordered = sorted(comp_faces.values(), key=len, reverse=True)

        req_indices = {int(i) for i in (cut_spec.get("component_indices") or [])}
        chosen_indices: set[int] = set()
        if req_indices:
            chosen_indices = {i for i in req_indices if 0 <= i < len(ordered)}
        elif seed_pts:
            for sp in seed_pts:
                best_i = 0
                best_d = float("inf")
                for idx, fis in enumerate(ordered):
                    step = max(1, len(fis) // 64)
                    for fi in fis[::step]:
                        d = ((mw @ bm.faces[fi].calc_center_median()) - sp).length
                        if d < best_d:
                            best_d = d
                            best_i = idx
                chosen_indices.add(best_i)
        else:
            chosen_indices = {0} if ordered else set()

        protected_faces = set()
        selected_faces = set()
        base_faces = set()
        selected_candidate: set[int] = set()
        for ci in chosen_indices:
            selected_candidate.update(ordered[ci])
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            if hard_boxes and _point_in_any_box(wc, hard_boxes):
                protected_faces.add(f.index)
                base_faces.add(f.index)
                continue
            hit = f.index in selected_candidate
            if flip:
                hit = not hit
            if hit:
                selected_faces.add(f.index)
            else:
                base_faces.add(f.index)
        if selected_faces:
            pts = [mw @ bm.faces[i].calc_center_median() for i in list(selected_faces)[::max(1, len(selected_faces) // 64)]]
            socket_origin = sum(pts, Vector((0.0, 0.0, 0.0))) / max(1, len(pts))
    else:
        raise ValueError(f"Unsupported selection_mode: {mode}")

    # Guarantee zero protected breach
    breach = selected_faces & protected_faces
    if breach:
        selected_faces -= breach
        base_faces |= breach

    info = {
        "selection_mode": mode,
        "bisected_face_count": bisect_count,
        "selected_face_count": len(selected_faces),
        "base_face_count": len(base_faces),
        "protected_face_count": len(protected_faces),
        "protected_breach_count": len(selected_faces & protected_faces),
        "socket_origin_blender": [round(float(socket_origin.x), 5), round(float(socket_origin.y), 5), round(float(socket_origin.z), 5)],
        "socket_normal_blender": [round(float(socket_normal.x), 5), round(float(socket_normal.y), 5), round(float(socket_normal.z), 5)],
    }
    return bm, selected_faces, base_faces, protected_faces, info


def _build_submesh_object_from_faces(
    src_obj: bpy.types.Object,
    bm_full: bmesh.types.BMesh,
    keep_face_indices: set[int],
    name: str,
) -> tuple[bpy.types.Object, bmesh.types.BMesh]:
    """Create a fresh object containing ONLY keep_face_indices from bm_full."""
    bm_sub = bm_full.copy()
    bm_sub.faces.ensure_lookup_table()
    bm_sub.faces.index_update()
    to_delete = [f for f in bm_sub.faces if f.index not in keep_face_indices]
    if to_delete:
        bmesh.ops.delete(bm_sub, geom=to_delete, context="FACES")
    bm_sub.verts.ensure_lookup_table()
    orphan_verts = [v for v in bm_sub.verts if len(v.link_faces) == 0]
    if orphan_verts:
        bmesh.ops.delete(bm_sub, geom=orphan_verts, context="VERTS")
    bm_sub.normal_update()
    mesh_data = bpy.data.meshes.new(name)
    bm_sub.to_mesh(mesh_data)
    new_obj = bpy.data.objects.new(name, mesh_data)
    new_obj.matrix_world = src_obj.matrix_world.copy()
    bpy.context.scene.collection.objects.link(new_obj)
    return new_obj, bm_sub


def _export_single_object_glb(obj: bpy.types.Object, out_path: str, export_normals: bool) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(target),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_normals=bool(export_normals),
        export_yup=True,
    )


def _select_primary_target_object(object_name: str = "") -> bpy.types.Object:
    objs = _target_mesh_objects(object_name)
    if not objs:
        raise ValueError("No mesh objects found in Blender scene.")
    if len(objs) == 1 or object_name:
        return objs[0]
    return max(objs, key=lambda o: len(o.data.polygons))


def preview_region_selection(
    object_name: str = "",
    cut_spec: dict[str, Any] | None = None,
    preview_glb_path: str = "",
    export_normals: bool = False,
) -> dict[str, Any]:
    """Evaluate a region selection non-destructively and optionally export a color-coded preview GLB."""
    ensure_object_mode()
    obj = _select_primary_target_object(object_name)
    all_objs = _target_mesh_objects("")
    _gmin, _gmax, scene_diag = _scene_bounds_and_diag(all_objs)
    spec = dict(cut_spec or {})

    bm, sel_faces, base_faces, prot_faces, info = _partition_bmesh_by_spec(obj, spec, scene_diag, do_bisect=True)
    try:
        # Measure boundary metrics on the selected submesh (in-memory)
        sel_obj, sel_bm = _build_submesh_object_from_faces(obj, bm, sel_faces, f"{obj.name}_PreviewSel")
        sel_boundary = _measure_boundary_loops_bm(sel_bm, obj.matrix_world)
        sel_audit = _audit_connected_components_bm(sel_bm, obj.matrix_world, scene_diag, max_entries=20)
        sel_mesh = sel_obj.data
        sel_bm.free()
        bpy.data.objects.remove(sel_obj, do_unlink=True)
        if sel_mesh and sel_mesh.users == 0:
            bpy.data.meshes.remove(sel_mesh, do_unlink=True)

        sel_verts_set: set[int] = set()
        for fi in sel_faces:
            for v in bm.faces[fi].verts:
                sel_verts_set.add(v.index)

        out_glb = ""
        if preview_glb_path:
            # Export a temporary 3-material color-coded preview without altering the source object
            prev_mesh = bpy.data.meshes.new(f"{obj.name}_RegionPreview")
            bm_prev = bm.copy()
            bm_prev.faces.ensure_lookup_table()
            bm_prev.faces.index_update()
            for f in bm_prev.faces:
                if f.index in sel_faces:
                    f.material_index = 0
                elif f.index in prot_faces:
                    f.material_index = 2
                else:
                    f.material_index = 1
            bm_prev.normal_update()
            bm_prev.to_mesh(prev_mesh)
            bm_prev.free()

            prev_obj = bpy.data.objects.new(f"{obj.name}_RegionPreview", prev_mesh)
            prev_obj.matrix_world = obj.matrix_world.copy()
            bpy.context.scene.collection.objects.link(prev_obj)

            mat_sel = _make_flat_mat("Mat_F3D_PreviewSelected", (0.14, 0.78, 0.70, 1.0), roughness=0.45)
            mat_base = _make_flat_mat("Mat_F3D_PreviewBase", (0.58, 0.60, 0.64, 1.0), roughness=0.58)
            mat_prot = _make_flat_mat("Mat_F3D_PreviewProtected", (0.24, 0.48, 0.92, 1.0), roughness=0.48)
            prev_mesh.materials.append(mat_sel)
            prev_mesh.materials.append(mat_base)
            prev_mesh.materials.append(mat_prot)

            _export_single_object_glb(prev_obj, preview_glb_path, export_normals=export_normals)
            out_glb = str(Path(preview_glb_path).resolve())
            bpy.data.objects.remove(prev_obj, do_unlink=True)
            bpy.data.meshes.remove(prev_mesh, do_unlink=True)

        return {
            **info,
            "object_name": obj.name,
            "selected_vertex_count": len(sel_verts_set),
            "scene_diagonal": round(float(scene_diag), 5),
            "boundary_metrics": sel_boundary,
            "floating_audit": sel_audit,
            "preview_glb_path": out_glb,
        }
    finally:
        bm.free()


def _make_flat_mat(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.5) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return mat
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def extract_component_region(
    object_name: str = "",
    cut_spec: dict[str, Any] | None = None,
    extracted_glb_path: str = "",
    trimmed_base_glb_path: str = "",
    export_normals: bool = False,
    repair_mount_surface: bool = False,
) -> dict[str, Any]:
    """Non-destructively split a working mesh into extracted component & trimmed base GLBs."""
    if not extracted_glb_path or not trimmed_base_glb_path:
        raise ValueError("Both extracted_glb_path and trimmed_base_glb_path are required.")
    ensure_object_mode()
    obj = _select_primary_target_object(object_name)
    all_objs = _target_mesh_objects("")
    _gmin, _gmax, scene_diag = _scene_bounds_and_diag(all_objs)
    spec = dict(cut_spec or {})

    bm, sel_faces, base_faces, prot_faces, info = _partition_bmesh_by_spec(obj, spec, scene_diag, do_bisect=True)
    if not sel_faces:
        bm.free()
        raise ValueError("Selection captured 0 faces. Adjust cut plane, box, or seed position/radius.")
    if not base_faces:
        bm.free()
        raise ValueError("Selection captured 100% of the asset — base would be empty. Narrow selection or flip side.")
    if info["protected_breach_count"] > 0:
        bm.free()
        raise RuntimeError(f"Protected region safety breach ({info['protected_breach_count']} faces). Extraction aborted.")

    try:
        ext_obj, ext_bm = _build_submesh_object_from_faces(obj, bm, sel_faces, f"{obj.name}_Extracted")
        base_obj, base_bm = _build_submesh_object_from_faces(obj, bm, base_faces, f"{obj.name}_TrimmedBase")

        mount_repaired = False
        if repair_mount_surface:
            bd_edges = [e for e in base_bm.edges if len(e.link_faces) == 1]
            bd_metrics_pre = _measure_boundary_loops_bm(base_bm, obj.matrix_world)
            # Only fill small bounded mount cutouts — never cap large intentional openings!
            total_area = sum(f.calc_area() for f in base_bm.faces) or 1e-9
            rad = float(bd_metrics_pre["interface_radius"])
            est_hole_area = math.pi * rad * rad
            if 0 < len(bd_edges) <= 2500 and bd_metrics_pre["boundary_loop_count"] <= 4 and (est_hole_area / total_area) < 0.12:
                try:
                    res_fill = bmesh.ops.holes_fill(base_bm, edges=bd_edges, sides=0)
                    new_faces = list(res_fill.get("faces") or [])
                    if not new_faces:
                        # Fallback contextual create on individual loops
                        res_cc = bmesh.ops.contextual_create(base_bm, geom=bd_edges)
                        new_faces = list(res_cc.get("faces") or [])
                    if new_faces:
                        bmesh.ops.triangulate(base_bm, faces=new_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
                        bmesh.ops.recalc_face_normals(base_bm, faces=list(base_bm.faces))
                        base_bm.normal_update()
                        base_bm.to_mesh(base_obj.data)
                        mount_repaired = True
                except Exception:
                    mount_repaired = False

        ext_boundary = _measure_boundary_loops_bm(ext_bm, obj.matrix_world)
        base_boundary = _measure_boundary_loops_bm(base_bm, obj.matrix_world)
        ext_audit = _audit_connected_components_bm(ext_bm, obj.matrix_world, scene_diag, max_entries=30)

        ext_min, ext_max = _world_aabb(ext_obj)
        base_min, base_max = _world_aabb(base_obj)

        _export_single_object_glb(ext_obj, extracted_glb_path, export_normals=export_normals)
        _export_single_object_glb(base_obj, trimmed_base_glb_path, export_normals=export_normals)

        # Prefer measured boundary centroid/radius when a real cut loop exists
        if ext_boundary["boundary_edge_count"] > 0:
            sock_origin = ext_boundary["interface_centroid_blender"]
            iface_radius = ext_boundary["interface_radius"]
            iface_diam = ext_boundary["interface_diameter"]
        else:
            sock_origin = info["socket_origin_blender"]
            iface_radius = max(0.02, 0.25 * (ext_max - ext_min).length)
            iface_diam = iface_radius * 2.0

        ext_mesh = ext_obj.data
        base_mesh = base_obj.data
        ext_bm.free()
        base_bm.free()
        bpy.data.objects.remove(ext_obj, do_unlink=True)
        bpy.data.objects.remove(base_obj, do_unlink=True)
        bpy.data.meshes.remove(ext_mesh, do_unlink=True)
        bpy.data.meshes.remove(base_mesh, do_unlink=True)

        return {
            **info,
            "object_name": obj.name,
            "scene_diagonal": round(float(scene_diag), 5),
            "mount_surface_repaired": mount_repaired,
            "extracted_glb_path": str(Path(extracted_glb_path).resolve()),
            "trimmed_base_glb_path": str(Path(trimmed_base_glb_path).resolve()),
            "extracted_aabb_blender": [[round(float(x), 5) for x in ext_min], [round(float(x), 5) for x in ext_max]],
            "trimmed_base_aabb_blender": [[round(float(x), 5) for x in base_min], [round(float(x), 5) for x in base_max]],
            "extracted_boundary_metrics": ext_boundary,
            "base_boundary_metrics": base_boundary,
            "socket_origin_blender": sock_origin,
            "socket_normal_blender": info["socket_normal_blender"],
            "interface_radius": round(float(iface_radius), 5),
            "interface_diameter": round(float(iface_diam), 5),
            "floating_audit": ext_audit,
        }
    finally:
        bm.free()


def analyze_component_interface(
    object_name: str = "",
    interface_plane_origin: list[float] | None = None,
    interface_plane_normal: list[float] | None = None,
    num_z_bins: int = 20,
    max_components: int = 40,
) -> dict[str, Any]:
    """Analyze a standalone component mesh: Z-slice profile (pedestal/neck), floaters & boundary density.

    Strictly read-only on the source object (bisection happens only on an in-memory copy).
    """
    ensure_object_mode()
    obj = _select_primary_target_object(object_name)
    mw = obj.matrix_world.copy()
    bmin, bmax = _world_aabb(obj)
    scene_diag = max(1e-5, (bmax - bmin).length)
    z_span = max(1e-5, bmax.z - bmin.z)

    bm = _mesh_to_bmesh_world_ready(obj)
    try:
        bins = max(8, min(40, int(num_z_bins)))
        bin_stats: list[dict[str, Any]] = []
        pts_world = [mw @ v.co for v in bm.verts]
        for bi in range(bins):
            z0 = bmin.z + (z_span * bi / bins)
            z1 = bmin.z + (z_span * (bi + 1) / bins)
            slice_pts = [p for p in pts_world if z0 <= p.z <= z1]
            if not slice_pts:
                bin_stats.append(
                    {"bin": bi, "z_min": round(z0, 4), "z_max": round(z1, 4), "z_pct": round((bi + 0.5) / bins * 100.0, 1), "count": 0, "x_span": 0.0, "y_span": 0.0, "avg_span": 0.0, "center_y": 0.0}
                )
                continue
            xs = [p.x for p in slice_pts]
            ys = [p.y for p in slice_pts]
            x_sp = max(xs) - min(xs)
            y_sp = max(ys) - min(ys)
            bin_stats.append(
                {
                    "bin": bi,
                    "z_min": round(z0, 4),
                    "z_max": round(z1, 4),
                    "z_pct": round((bi + 0.5) / bins * 100.0, 1),
                    "count": len(slice_pts),
                    "x_span": round(x_sp, 4),
                    "y_span": round(y_sp, 4),
                    "avg_span": round(0.5 * (x_sp + y_sp), 4),
                    "center_y": round(sum(ys) / len(ys), 4),
                }
            )

        # Detect possible wide pedestal/base in bottom 15% and true neck pinch in 8%-40% Z
        bottom_bins = [b for b in bin_stats if b["z_pct"] <= 15.0 and b["count"] > 0]
        neck_search_bins = [b for b in bin_stats if 8.0 <= b["z_pct"] <= 42.0 and b["count"] > 0]
        detected_pedestal = False
        pedestal_z_max = None
        detected_neck_z = None
        if bottom_bins and neck_search_bins:
            bot_max = max(b["avg_span"] for b in bottom_bins)
            min_neck = min(neck_search_bins, key=lambda b: b["avg_span"])
            if bot_max > min_neck["avg_span"] * 1.18 and min_neck["z_min"] > bmin.z:
                detected_pedestal = True
                pedestal_z_max = round(float(min_neck["z_min"]), 4)
            detected_neck_z = round(float(0.5 * (min_neck["z_min"] + min_neck["z_max"])), 4)

        floating_audit = _audit_connected_components_bm(bm, mw, scene_diag, max_entries=max_components)
        full_boundary = _measure_boundary_loops_bm(bm, mw)

        # Measure true interface boundary density via non-destructive slice copy
        slice_boundary: dict[str, Any] = full_boundary
        slice_origin = None
        slice_normal = None
        if interface_plane_origin and len(interface_plane_origin) == 3:
            slice_origin = Vector(tuple(float(x) for x in interface_plane_origin))
            slice_normal = _normalize_vec(interface_plane_normal, (0.0, 0.0, 1.0))
        elif detected_neck_z is not None:
            cx = 0.5 * (bmin.x + bmax.x)
            cy = 0.5 * (bmin.y + bmax.y)
            slice_origin = Vector((cx, cy, detected_neck_z))
            slice_normal = Vector((0.0, 0.0, 1.0))

        if slice_origin is not None and slice_normal is not None:
            bm_slice = bm.copy()
            try:
                _bisect_subset_faces(bm_slice, mw, slice_origin, slice_normal, [])
                upper_faces = {
                    f.index for f in bm_slice.faces if ((mw @ f.calc_center_median()) - slice_origin).dot(slice_normal) >= 0.0
                }
                if upper_faces and len(upper_faces) < len(bm_slice.faces):
                    tmp_obj, tmp_bm = _build_submesh_object_from_faces(obj, bm_slice, upper_faces, f"{obj.name}_TmpSlice")
                    slice_boundary = _measure_boundary_loops_bm(tmp_bm, mw)
                    tmp_mesh = tmp_obj.data
                    tmp_bm.free()
                    bpy.data.objects.remove(tmp_obj, do_unlink=True)
                    bpy.data.meshes.remove(tmp_mesh, do_unlink=True)
            finally:
                bm_slice.free()

        micro_specks = sum(1 for c in floating_audit if c["recommended_action"] == "candidate_micro_speck")
        inspect_details = sum(1 for c in floating_audit if c["recommended_action"] == "inspect_detail")
        return {
            "object_name": obj.name,
            "vertex_count": len(bm.verts),
            "face_count": len(bm.faces),
            "aabb_blender": [[round(float(x), 5) for x in bmin], [round(float(x), 5) for x in bmax]],
            "scene_diagonal": round(float(scene_diag), 5),
            "detected_pedestal": detected_pedestal,
            "pedestal_z_max": pedestal_z_max,
            "detected_neck_z": detected_neck_z,
            "slice_plane_origin": [round(float(x), 5) for x in slice_origin] if slice_origin is not None else None,
            "slice_plane_normal": [round(float(x), 5) for x in slice_normal] if slice_normal is not None else None,
            "z_profile": bin_stats,
            "full_boundary_metrics": full_boundary,
            "interface_boundary_metrics": slice_boundary,
            "component_count": len(floating_audit),
            "micro_speck_count": micro_specks,
            "inspect_detail_count": inspect_details,
            "floating_audit": floating_audit,
        }
    finally:
        bm.free()
