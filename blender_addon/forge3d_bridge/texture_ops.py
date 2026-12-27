"""Pure bpy/bmesh/mathutils Phase 5A.1 proxy optimization, fallback UV, Cycles baking & proof rendering.

Strictly zero third-party pip dependencies (stdlib + bpy + bmesh + mathutils only).

Empirical Blender 5.2 notes:
- `DecimateModifier.delimit` (SHARP/SEAM/MATERIAL/UV) does NOT affect `COLLAPSE` mode
  (only `DISSOLVE` / planar mode). Feature preservation in `COLLAPSE` uses calibrated
  continuous vertex-group weights (`Forge3D_DecimateProtect`) + `invert_vertex_group=True`.
- `view_settings.view_transform = 'Raw'` is enforced whenever saving linear/non-color
  baked maps (normals, AO, curvature, cavity, component_id, position_ws.exr, normal_ws.exr)
  so AgX tone-mapping never corrupts data textures.
"""

from __future__ import annotations

import array
import json
import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import geometry_ops, inspection_render


def _ensure_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    return nt


def _clear_scene_clean() -> None:
    geometry_ops.reset_scene()
    for grp in list(bpy.data.node_groups):
        if grp.users == 0:
            bpy.data.node_groups.remove(grp)


def _world_bbox_of_objects(objs: list[bpy.types.Object]) -> tuple[Vector, Vector, float]:
    mn = Vector((float("inf"), float("inf"), float("inf")))
    mx = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mn.x = min(mn.x, wc.x)
            mn.y = min(mn.y, wc.y)
            mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x)
            mx.y = max(mx.y, wc.y)
            mx.z = max(mx.z, wc.z)
    if mn.x == float("inf"):
        mn = Vector((-0.5, -0.5, -0.5))
        mx = Vector((0.5, 0.5, 0.5))
    diag = (mx - mn).length
    return mn, mx, max(diag, 1e-6)


def _obj_tri_count(obj: bpy.types.Object) -> int:
    me = obj.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def _obj_topology_metrics(obj: bpy.types.Object) -> dict[str, Any]:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        open_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        nm_edges = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        degen = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
        comps = geometry_ops.count_connected_components(bm) if len(bm.verts) else 0
        return {
            "vertex_count": len(bm.verts),
            "triangle_count": len(bm.faces),
            "open_boundary_edges": open_edges,
            "non_manifold_edges": nm_edges,
            "degenerate_triangles": degen,
            "components": comps,
            "watertight": (open_edges == 0 and nm_edges == 0 and len(bm.faces) > 0),
        }
    finally:
        bm.free()


def _collapse_degenerates_safe(obj: bpy.types.Object, area_eps: float = 1e-10) -> int:
    bm = bmesh.new()
    removed = 0
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.edges.ensure_lookup_table()
        before_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        bad_faces = [f for f in bm.faces if f.calc_area() < area_eps]
        if bad_faces:
            bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=list(bm.edges))
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            # Only remove remaining truly degenerate faces if boundary edges do not grow
            still_bad = [f for f in bm.faces if f.calc_area() < area_eps]
            for f in still_bad:
                if f.is_valid:
                    shortest = min(f.edges, key=lambda e: e.calc_length())
                    if shortest.is_valid and not shortest.is_boundary:
                        try:
                            bmesh.ops.collapse(bm, edges=[shortest])
                            removed += 1
                        except Exception:
                            pass
            bm.edges.ensure_lookup_table()
            after_bd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
            if after_bd > before_bd:
                # Safe revert: skip destructive collapse
                return 0
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        obj.data.update()
        return removed
    finally:
        bm.free()


def _build_bvh_world(obj: bpy.types.Object) -> tuple[BVHTree, bmesh.types.BMesh]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    mw = obj.matrix_world
    for v in bm.verts:
        v.co = mw @ v.co
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)
    return bvh, bm


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _heat_color(t: float) -> tuple[float, float, float, float]:
    """Map normalized [0, 1] distance -> Blue -> Cyan -> Green -> Yellow -> Red."""
    x = max(0.0, min(1.0, float(t)))
    if x < 0.25:
        u = x / 0.25
        return (0.05, 0.20 + 0.70 * u, 0.92, 1.0)
    if x < 0.50:
        u = (x - 0.25) / 0.25
        return (0.05 + 0.15 * u, 0.90, 0.92 - 0.78 * u, 1.0)
    if x < 0.75:
        u = (x - 0.50) / 0.25
        return (0.20 + 0.78 * u, 0.90 - 0.08 * u, 0.14, 1.0)
    u = (x - 0.75) / 0.25
    return (0.98, 0.82 - 0.68 * u, 0.14 - 0.06 * u, 1.0)


def _count_pairwise_bvh_overlaps(objs: list[bpy.types.Object]) -> dict[str, int]:
    """Count overlapping triangle pairs across independent rigid mesh objects."""
    if len(objs) < 2:
        return {}
    trees: list[tuple[str, BVHTree, bmesh.types.BMesh]] = []
    try:
        for obj in objs:
            tree, bm = _build_bvh_world(obj)
            trees.append((obj.name, tree, bm))
        overlaps: dict[str, int] = {}
        for i in range(len(trees)):
            for j in range(i + 1, len(trees)):
                n1, t1, _ = trees[i]
                n2, t2, _ = trees[j]
                pairs = t1.overlap(t2)
                overlaps[f"{n1}__{n2}"] = len(pairs)
        return overlaps
    finally:
        for _, _, bm in trees:
            bm.free()


def _zone_tri_counts(
    obj: bpy.types.Object, zones: list[dict[str, Any]]
) -> dict[str, int]:
    if not zones:
        return {}
    mw = obj.matrix_world
    counts = {str(z.get("label", f"zone_{i}")): 0 for i, z in enumerate(zones)}
    for poly in obj.data.polygons:
        wc = mw @ poly.center
        for i, z in enumerate(zones):
            bmin = z["bounds_min"]
            bmax = z["bounds_max"]
            if (
                bmin[0] <= wc.x <= bmax[0]
                and bmin[1] <= wc.y <= bmax[1]
                and bmin[2] <= wc.z <= bmax[2]
            ):
                counts[str(z.get("label", f"zone_{i}"))] += 1
    return counts


def _assign_protection_vertex_group(
    obj: bpy.types.Object,
    *,
    zones: list[dict[str, Any]],
    socket_positions: list[list[float]],
    diag: float,
    curvature_weight: float = 0.25,
    sharp_edge_weight: float = 0.45,
    boundary_weight: float = 0.75,
    socket_radius_ratio: float = 0.035,
) -> tuple[str, int]:
    """Assign continuous calibrated protection weights (0.0 .. 0.90) to Forge3D_DecimateProtect."""
    vg_name = "Forge3D_DecimateProtect"
    existing = obj.vertex_groups.get(vg_name)
    if existing is not None:
        obj.vertex_groups.remove(existing)
    vg = obj.vertex_groups.new(name=vg_name)

    me = obj.data
    n_verts = len(me.vertices)
    if n_verts == 0:
        return vg_name, 0

    weights = [0.0] * n_verts
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        mw = obj.matrix_world

        # Dihedral curvature & sharp mechanical edge ramp + open boundary protection
        for e in bm.edges:
            n_faces = len(e.link_faces)
            if n_faces == 1:
                w = boundary_weight
            elif n_faces == 2:
                ang = e.calc_face_angle(0.0)
                deg = math.degrees(ang)
                if deg >= 42.0:
                    w = sharp_edge_weight
                elif deg >= 16.0:
                    t = (deg - 16.0) / (42.0 - 16.0)
                    w = curvature_weight * t
                else:
                    w = 0.0
            else:
                w = boundary_weight
            if w > 0.0:
                for v in e.verts:
                    if w > weights[v.index]:
                        weights[v.index] = w

        sock_vecs = [Vector(p) for p in socket_positions]
        sock_rad = max(1e-5, diag * float(socket_radius_ratio))

        for v in bm.verts:
            idx = v.index
            wc = mw @ v.co
            add_w = 0.0
            for z in zones:
                bmin = z["bounds_min"]
                bmax = z["bounds_max"]
                if (
                    bmin[0] <= wc.x <= bmax[0]
                    and bmin[1] <= wc.y <= bmax[1]
                    and bmin[2] <= wc.z <= bmax[2]
                ):
                    zw = float(z.get("weight", 0.35))
                    if zw > add_w:
                        add_w = zw
            if sock_vecs:
                for sv in sock_vecs:
                    if (wc - sv).length <= sock_rad:
                        add_w = max(add_w, boundary_weight)
                        break
            if add_w > 0.0:
                weights[idx] = min(0.90, max(weights[idx], add_w))
    finally:
        bm.free()

    protected_count = 0
    for idx, w in enumerate(weights):
        if w > 1e-4:
            vg.add([idx], float(w), "REPLACE")
            protected_count += 1
    return vg_name, protected_count


def generate_decimated_proxy(
    source_glb_path: str,
    output_glb_path: str,
    *,
    target_triangles: int = 70000,
    per_object_targets: dict[str, int] | None = None,
    min_object_triangles: int = 250,
    feature_protection_zones: list[dict[str, Any]] | None = None,
    socket_positions_blender: list[list[float]] | None = None,
    vg_factor: float = 0.25,
    curvature_weight: float = 0.25,
    sharp_edge_weight: float = 0.45,
    boundary_weight: float = 0.75,
    dist_diag_glb_path: str = "",
    heat_max_dist_ratio: float = 0.006,
    merge_source_vertices: bool = True,
) -> dict[str, Any]:
    """Generate a non-destructive feature-weighted decimated baking proxy preserving hierarchy & sockets."""
    t0 = time.perf_counter()
    _clear_scene_clean()

    src = Path(source_glb_path).resolve()
    out = Path(output_glb_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Master GLB not found: {src}")

    geometry_ops.import_model(str(src), merge_vertices=merge_source_vertices, import_shading="NORMALS")
    meshes = geometry_ops.get_mesh_objects()
    if not meshes:
        raise ValueError(f"No mesh objects found in {src}")
    empties = [o for o in bpy.context.scene.objects if o.type == "EMPTY"]

    _, _, diag = _world_bbox_of_objects(meshes)
    zones = list(feature_protection_zones or [])
    sock_pts = list(socket_positions_blender or [])

    # Also auto-include Socket_* empty world positions for rim protection
    for em in empties:
        if em.name.startswith("Socket_"):
            loc = em.matrix_world.translation
            sock_pts.append([float(loc.x), float(loc.y), float(loc.z)])

    hi_overlaps = _count_pairwise_bvh_overlaps(meshes)
    total_hi_tris = sum(_obj_tri_count(o) for o in meshes)

    # Compute per-object triangle targets (never merge rigid components!)
    targets: dict[str, int] = {}
    if per_object_targets:
        for obj in meshes:
            matched = None
            for k, val in per_object_targets.items():
                if k == obj.name or k.lower() in obj.name.lower():
                    matched = int(val)
                    break
            hi_t = _obj_tri_count(obj)
            targets[obj.name] = max(min_object_triangles, min(hi_t, matched if matched is not None else int(round(target_triangles * hi_t / max(1, total_hi_tris)))))
    else:
        for obj in meshes:
            hi_t = _obj_tri_count(obj)
            alloc = int(round(target_triangles * (hi_t / max(1, total_hi_tris))))
            targets[obj.name] = max(min(hi_t, min_object_triangles), min(hi_t, alloc))

    hi_bvhs: dict[str, tuple[BVHTree, bmesh.types.BMesh]] = {}
    hi_stats: dict[str, dict[str, Any]] = {}
    hi_zone_counts: dict[str, dict[str, int]] = {}
    diag_copies: list[bpy.types.Object] = []
    obj_reports: list[dict[str, Any]] = []
    all_dists: list[float] = []

    try:
        for obj in meshes:
            # Keep immutable high-poly BVH for exact surface distance evaluation
            hi_bvhs[obj.name] = _build_bvh_world(obj)
            hi_stats[obj.name] = _obj_topology_metrics(obj)
            hi_zone_counts[obj.name] = _zone_tri_counts(obj, zones)

            hi_t = hi_stats[obj.name]["triangle_count"]
            tgt_t = targets[obj.name]
            ratio = max(0.001, min(1.0, float(tgt_t) / max(1, hi_t)))

            vg_name, prot_v_cnt = _assign_protection_vertex_group(
                obj,
                zones=zones,
                socket_positions=sock_pts,
                diag=diag,
                curvature_weight=curvature_weight,
                sharp_edge_weight=sharp_edge_weight,
                boundary_weight=boundary_weight,
            )

            # Note: In Blender 5.2, DecimateModifier.delimit only applies to DISSOLVE, not COLLAPSE.
            if ratio < 0.9999:
                mod = obj.modifiers.new(name="Forge3D_ProxyDecimate", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = ratio
                mod.use_collapse_triangulate = True
                if prot_v_cnt > 0 and vg_factor > 0.0:
                    mod.vertex_group = vg_name
                    mod.invert_vertex_group = True
                    mod.vertex_group_factor = float(vg_factor)
                geometry_ops.apply_modifier(obj, mod.name)

            degen_collapsed = _collapse_degenerates_safe(obj)
            geometry_ops.set_smooth_shading(obj)

            lo_stat = _obj_topology_metrics(obj)
            lo_zones = _zone_tri_counts(obj, zones)
            hi_z = hi_zone_counts[obj.name]
            global_keep_ratio = float(lo_stat["triangle_count"]) / max(1, hi_t)
            zone_retention: dict[str, dict[str, Any]] = {}
            for zlabel, z_hi in hi_z.items():
                z_lo = lo_zones.get(zlabel, 0)
                z_keep = float(z_lo) / max(1, z_hi)
                zone_retention[zlabel] = {
                    "high_tris": z_hi,
                    "proxy_tris": z_lo,
                    "keep_ratio": round(z_keep, 4),
                    "density_boost_vs_global": round(z_keep / max(1e-6, global_keep_ratio), 3),
                }

            # Exact BVH surface distance from every proxy vertex to high-poly master
            hi_tree, _ = hi_bvhs[obj.name]
            mw = obj.matrix_world
            v_dists: list[float] = []
            for v in obj.data.vertices:
                wc = mw @ v.co
                _loc, _nrm, _idx, d = hi_tree.find_nearest(wc)
                val = float(d) if d is not None else 0.0
                v_dists.append(val)
            all_dists.extend(v_dists)
            s_dists = sorted(v_dists)
            mean_d = sum(s_dists) / max(1, len(s_dists))
            p50 = _percentile(s_dists, 50.0)
            p95 = _percentile(s_dists, 95.0)
            p99 = _percentile(s_dists, 99.0)
            dmax = s_dists[-1] if s_dists else 0.0

            # Build optional vertex-color surface-distance diagnostic copy
            if dist_diag_glb_path:
                dup = obj.copy()
                dup.data = obj.data.copy()
                bpy.context.scene.collection.objects.link(dup)
                c_attr = dup.data.color_attributes.get("DistHeat")
                if c_attr is None:
                    c_attr = dup.data.color_attributes.new(name="DistHeat", type="BYTE_COLOR", domain="CORNER")
                max_ref = max(1e-6, diag * float(heat_max_dist_ratio))
                col_flat = [0.0] * (len(dup.data.loops) * 4)
                for li, loop in enumerate(dup.data.loops):
                    r, g, b, a = _heat_color(v_dists[loop.vertex_index] / max_ref)
                    base = li * 4
                    col_flat[base] = r
                    col_flat[base + 1] = g
                    col_flat[base + 2] = b
                    col_flat[base + 3] = a
                c_attr.data.foreach_set("color", col_flat)
                dup.data.color_attributes.active_color = c_attr
                diag_copies.append(dup)

            # Remove temporary decimation helper group before export
            vg_rm = obj.vertex_groups.get(vg_name)
            if vg_rm is not None:
                obj.vertex_groups.remove(vg_rm)

            obj_reports.append(
                {
                    "object_name": obj.name,
                    "high_verts": hi_stats[obj.name]["vertex_count"],
                    "high_tris": hi_t,
                    "target_tris": tgt_t,
                    "proxy_verts": lo_stat["vertex_count"],
                    "proxy_tris": lo_stat["triangle_count"],
                    "reduction_ratio": round(float(hi_t) / max(1, lo_stat["triangle_count"]), 3),
                    "protected_verts": prot_v_cnt,
                    "degenerates_collapsed": degen_collapsed,
                    "new_open_boundary_edges": max(0, lo_stat["open_boundary_edges"] - hi_stats[obj.name]["open_boundary_edges"]),
                    "new_non_manifold_edges": max(0, lo_stat["non_manifold_edges"] - hi_stats[obj.name]["non_manifold_edges"]),
                    "proxy_open_boundary_edges": lo_stat["open_boundary_edges"],
                    "proxy_non_manifold_edges": lo_stat["non_manifold_edges"],
                    "proxy_degenerate_triangles": lo_stat["degenerate_triangles"],
                    "proxy_components": lo_stat["components"],
                    "proxy_watertight": lo_stat["watertight"],
                    "dist_mean": round(mean_d, 6),
                    "dist_p50": round(p50, 6),
                    "dist_p95": round(p95, 6),
                    "dist_p99": round(p99, 6),
                    "dist_max": round(dmax, 6),
                    "dist_p95_pct_diag": round(100.0 * p95 / diag, 4),
                    "dist_max_pct_diag": round(100.0 * dmax / diag, 4),
                    "zone_retention": zone_retention,
                }
            )

        lo_overlaps = _count_pairwise_bvh_overlaps(meshes)

        # Export optional distance heatmap diagnostic GLB (without polluting main proxy)
        if dist_diag_glb_path and diag_copies:
            diag_out = Path(dist_diag_glb_path).resolve()
            diag_out.parent.mkdir(parents=True, exist_ok=True)
            geometry_ops.ensure_object_mode()
            geometry_ops.deselect_all()
            for d in diag_copies:
                d.select_set(True)
            bpy.ops.export_scene.gltf(
                filepath=str(diag_out),
                export_format="GLB",
                use_selection=True,
                export_yup=True,
                export_normals=True,
                export_attributes=True,
                export_materials="NONE",
            )
            for d in diag_copies:
                bpy.data.objects.remove(d, do_unlink=True)
            diag_copies.clear()

        # Export main proxy GLB preserving hierarchy, empties, pivots & extras
        geometry_ops.ensure_object_mode()
        geometry_ops.deselect_all()
        for obj in meshes:
            obj.select_set(True)
        for em in empties:
            em.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(out),
            export_format="GLB",
            use_selection=True,
            export_apply=False,
            export_yup=True,
            export_normals=True,
            export_texcoords=False,
            export_extras=True,
            export_materials="NONE",
        )
    finally:
        for _, bm in hi_bvhs.values():
            bm.free()

    s_all = sorted(all_dists)
    total_lo_tris = sum(r["proxy_tris"] for r in obj_reports)
    total_lo_verts = sum(r["proxy_verts"] for r in obj_reports)
    total_hi_verts = sum(r["high_verts"] for r in obj_reports)

    return {
        "source_glb": str(src),
        "output_glb": str(out),
        "output_size_bytes": int(out.stat().st_size),
        "dist_diag_glb": str(Path(dist_diag_glb_path).resolve()) if dist_diag_glb_path else "",
        "bbox_diagonal": round(diag, 6),
        "object_count": len(meshes),
        "socket_count": sum(1 for e in empties if e.name.startswith("Socket_")),
        "total_high_verts": total_hi_verts,
        "total_high_tris": total_hi_tris,
        "total_proxy_verts": total_lo_verts,
        "total_proxy_tris": total_lo_tris,
        "total_reduction_ratio": round(float(total_hi_tris) / max(1, total_lo_tris), 3),
        "dist_mean": round(sum(s_all) / max(1, len(s_all)), 6),
        "dist_p50": round(_percentile(s_all, 50.0), 6),
        "dist_p95": round(_percentile(s_all, 95.0), 6),
        "dist_p99": round(_percentile(s_all, 99.0), 6),
        "dist_max": round(s_all[-1] if s_all else 0.0, 6),
        "dist_p95_pct_diag": round(100.0 * _percentile(s_all, 95.0) / diag, 4),
        "dist_max_pct_diag": round(100.0 * (s_all[-1] if s_all else 0.0) / diag, 4),
        "high_pairwise_overlaps": hi_overlaps,
        "proxy_pairwise_overlaps": lo_overlaps,
        "objects": obj_reports,
        "delimit_note": (
            "Blender 5.2 DECIMATE COLLAPSE ignores delimit flags; feature preservation uses "
            "calibrated continuous Forge3D_DecimateProtect weights (invert_vertex_group=True)."
        ),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def unwrap_proxy_smart_uv(
    proxy_glb_path: str,
    output_glb_path: str,
    *,
    resolution: int = 2048,
    padding_px: int = 8,
    angle_limit_deg: float = 66.0,
    feature_priority_zones: list[dict[str, Any]] | None = None,
    priority_scale: float = 1.6,
) -> dict[str, Any]:
    """Zero-dependency Blender 5.2 Smart UV + Pack fallback preserving hierarchy & sockets."""
    t0 = time.perf_counter()
    _clear_scene_clean()
    src = Path(proxy_glb_path).resolve()
    out = Path(output_glb_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.import_model(str(src), merge_vertices=False, import_shading="NORMALS")

    meshes = geometry_ops.get_mesh_objects()
    empties = [o for o in bpy.context.scene.objects if o.type == "EMPTY"]
    margin_norm = max(0.001, float(padding_px) / max(64.0, float(resolution)))
    zones = list(feature_priority_zones or [])

    for obj in meshes:
        geometry_ops.ensure_object_mode()
        geometry_ops.deselect_all()
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if not obj.data.uv_layers:
            obj.data.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(float(angle_limit_deg)),
            island_margin=margin_norm,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=False,
        )
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(rotate=True, margin=margin_norm)
        bpy.ops.object.mode_set(mode="OBJECT")

        # Optional bounded texel boost for focal zones before re-pack
        if zones and priority_scale > 1.01 and obj.data.uv_layers.active is not None:
            uv_layer = obj.data.uv_layers.active.data
            mw = obj.matrix_world
            boosted = False
            for poly in obj.data.polygons:
                wc = mw @ poly.center
                in_zone = any(
                    z["bounds_min"][0] <= wc.x <= z["bounds_max"][0]
                    and z["bounds_min"][1] <= wc.y <= z["bounds_max"][1]
                    and z["bounds_min"][2] <= wc.z <= z["bounds_max"][2]
                    for z in zones
                )
                if in_zone:
                    # Scale face UV loops around face centroid
                    cx = sum(uv_layer[li].uv.x for li in poly.loop_indices) / max(1, len(poly.loop_indices))
                    cy = sum(uv_layer[li].uv.y for li in poly.loop_indices) / max(1, len(poly.loop_indices))
                    for li in poly.loop_indices:
                        u, v = uv_layer[li].uv.x, uv_layer[li].uv.y
                        uv_layer[li].uv = (cx + (u - cx) * priority_scale, cy + (v - cy) * priority_scale)
                    boosted = True
            if boosted:
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.pack_islands(rotate=True, margin=margin_norm)
                bpy.ops.object.mode_set(mode="OBJECT")

    geometry_ops.ensure_object_mode()
    geometry_ops.deselect_all()
    for obj in meshes:
        if not obj.data.materials:
            mat = bpy.data.materials.get("Mat_Forge3D_UVProxy") or bpy.data.materials.new("Mat_Forge3D_UVProxy")
            _ensure_node_tree(mat)
            obj.data.materials.append(mat)
        obj.select_set(True)
    for em in empties:
        em.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_yup=True,
        export_normals=True,
        export_texcoords=True,
        export_tangents=True,
        export_extras=True,
        export_materials="EXPORT",
    )
    return {
        "method": "blender_smart_uv",
        "output_glb": str(out),
        "output_size_bytes": int(out.stat().st_size),
        "object_count": len(meshes),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def _configure_cycles_device(scene: bpy.types.Scene, prefer_gpu: bool = True) -> str:
    scene.render.engine = "CYCLES"
    if not prefer_gpu:
        scene.cycles.device = "CPU"
        return "CPU"
    try:
        addon = bpy.context.preferences.addons.get("cycles")
        if addon is not None:
            cp = addon.preferences
            # Prefer CUDA over OPTIX: empirically verified faster & zero cold JIT stall/miss drop on Blender 5.2
            for ctype in ("CUDA", "OPTIX"):
                try:
                    cp.compute_device_type = ctype
                    cp.refresh_devices()
                    has_dev = any(d.type == ctype for d in cp.devices)
                    if has_dev:
                        for d in cp.devices:
                            d.use = (d.type == ctype)
                        scene.cycles.device = "GPU"
                        scene.cycles.use_denoising = False
                        return ctype
                except Exception:
                    continue
    except Exception:
        pass
    scene.cycles.device = "CPU"
    return "CPU"


def _make_bake_target_image(name: str, res: int, *, alpha: bool, float_buffer: bool, colorspace: str = "Non-Color") -> bpy.types.Image:
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name=name, width=res, height=res, alpha=alpha, float_buffer=float_buffer)
    img.colorspace_settings.name = colorspace
    return img


def _save_image_raw(scene: bpy.types.Scene, img: bpy.types.Image, out_path: Path, *, file_format: str = "PNG", color_depth: str = "16", color_mode: str = "RGB") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prev_vt = scene.view_settings.view_transform
    prev_look = scene.view_settings.look
    prev_exp = scene.view_settings.exposure
    prev_gam = scene.view_settings.gamma
    prev_fmt = scene.render.image_settings.file_format
    prev_depth = scene.render.image_settings.color_depth
    prev_mode = scene.render.image_settings.color_mode
    try:
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.render.image_settings.file_format = file_format
        scene.render.image_settings.color_depth = color_depth
        scene.render.image_settings.color_mode = color_mode
        if file_format == "OPEN_EXR":
            img.filepath_raw = str(out_path)
            img.file_format = "OPEN_EXR"
            img.save_render(filepath=str(out_path), scene=scene)
        else:
            img.save_render(filepath=str(out_path), scene=scene)
    finally:
        scene.view_settings.view_transform = prev_vt
        scene.view_settings.look = prev_look
        scene.view_settings.exposure = prev_exp
        scene.view_settings.gamma = prev_gam
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_depth = prev_depth
        scene.render.image_settings.color_mode = prev_mode


def _set_active_bake_node(mat: bpy.types.Material, img: bpy.types.Image) -> bpy.types.Node:
    nt = _ensure_node_tree(mat)
    bake_node = nt.nodes.get("_Forge3D_BakeTarget")
    if bake_node is None:
        bake_node = nt.nodes.new("ShaderNodeTexImage")
        bake_node.name = "_Forge3D_BakeTarget"
    bake_node.image = img
    for n in nt.nodes:
        n.select = False
    bake_node.select = True
    nt.nodes.active = bake_node
    return bake_node


def _make_emit_solid_mat(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.0
    nt.nodes.new("ShaderNodeBsdfPrincipled")  # unused sentinel keeps Blender happy
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_emit_curvature_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.45
    mr.inputs["From Max"].default_value = 0.55
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    nt.links.new(geom.outputs["Pointiness"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_emit_cavity_mat(name: str, distance: float, samples: int = 16) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = int(samples)
    ao.inputs["Distance"].default_value = float(distance)
    nt.links.new(ao.outputs["AO"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_emit_world_pos_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    nt.links.new(geom.outputs["Position"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_emit_world_normal_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    nt.links.new(geom.outputs["Normal"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_smooth_cage(low_obj: bpy.types.Object, extrusion: float, *, adaptive_cage: bool = False) -> bpy.types.Object:
    """Create a smooth normal-extruded bake cage; adaptive_cage prevents crease self-intersection."""
    cage = low_obj.copy()
    cage.data = low_obj.data.copy()
    cage.name = f"_ForgeCage_{low_obj.name}"
    bpy.context.scene.collection.objects.link(cage)
    bm = bmesh.new()
    try:
        bm.from_mesh(cage.data)
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        base_ext = float(extrusion)
        if not adaptive_cage:
            for v in bm.verts:
                v.co += v.normal * base_ext
        else:
            bvh = BVHTree.FromBMesh(bm)
            probe_max = max(base_ext * 2.5, 1e-3)
            eps = max(1e-5, base_ext * 0.04)
            per_v_ext: list[float] = [base_ext] * len(bm.verts)
            for idx, v in enumerate(bm.verts):
                n = v.normal
                if n.length < 1e-6:
                    per_v_ext[idx] = 0.0
                    continue
                n = n.normalized()
                # Local edge-length ceiling prevents folding tiny triangles in eyes/lips/spikes
                min_edge = min((e.calc_length() for e in v.link_edges), default=probe_max)
                cap = min(base_ext, max(1e-4, min_edge * 0.42))
                # Probe outward along +n to detect opposing wall in narrow creases (eyelids, nostrils, curls)
                _loc_p, _nrm_p, _fi_p, dist_p = bvh.ray_cast(v.co + n * eps, n, probe_max)
                if dist_p is not None:
                    cap = min(cap, max(8e-5, float(dist_p + eps) * 0.35))
                per_v_ext[idx] = cap
            # One-pass neighbor-softening avoids abrupt cage height jumps across seam creases
            smoothed: list[float] = list(per_v_ext)
            for idx, v in enumerate(bm.verts):
                nb = [per_v_ext[e.other_vert(v).index] for e in v.link_edges]
                if nb:
                    smoothed[idx] = min(per_v_ext[idx], 0.65 * per_v_ext[idx] + 0.35 * (sum(nb) / len(nb)))
            for idx, v in enumerate(bm.verts):
                v.co += v.normal * smoothed[idx]
        bm.to_mesh(cage.data)
        cage.data.update()
    finally:
        bm.free()
    return cage


def _coverage_stats(cov_img: bpy.types.Image, island_img: bpy.types.Image) -> tuple[int, int, int, float]:
    """Compare high-poly coverage raster against low-poly UV island raster using RGB only (never alpha)."""
    n = cov_img.size[0] * cov_img.size[1] * 4
    cov_px = [0.0] * n
    isl_px = [0.0] * n
    cov_img.pixels.foreach_get(cov_px)
    island_img.pixels.foreach_get(isl_px)
    island_cnt = 0
    hit_cnt = 0
    miss_cnt = 0
    for i in range(0, n, 4):
        # Blender initializes bake buffers with alpha=1.0 even on cleared black gutter pixels
        if isl_px[i] > 0.5:
            island_cnt += 1
            if cov_px[i] > 0.5:
                hit_cnt += 1
            else:
                miss_cnt += 1
    miss_ratio = float(miss_cnt) / max(1, island_cnt)
    return island_cnt, hit_cnt, miss_cnt, miss_ratio


def _deterministic_component_color(idx: int) -> tuple[float, float, float, float]:
    palette = (
        (0.22, 0.55, 0.88, 1.0),
        (0.90, 0.45, 0.22, 1.0),
        (0.25, 0.78, 0.48, 1.0),
        (0.76, 0.34, 0.82, 1.0),
        (0.92, 0.78, 0.24, 1.0),
        (0.22, 0.80, 0.82, 1.0),
        (0.86, 0.28, 0.38, 1.0),
        (0.55, 0.68, 0.24, 1.0),
    )
    return palette[idx % len(palette)]


def _sanitize_file_token(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name.strip())
    return cleaned[:48] or "component"


def _attach_gltf_normal_ao_material(
    obj: bpy.types.Object,
    mat_name: str,
    normal_path: Path,
    ao_path: Path | None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=mat_name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.70, 0.72, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.52
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_img = bpy.data.images.load(str(normal_path), check_existing=False)
    n_img.colorspace_settings.name = "Non-Color"
    n_tex.image = n_img
    n_map = nt.nodes.new("ShaderNodeNormalMap")
    n_map.space = "TANGENT"
    n_map.inputs["Strength"].default_value = 1.0
    nt.links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
    nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Wire AO via glTF Material Output if supported in Blender 5.2 (keeps Base Color neutral!)
    if ao_path is not None and ao_path.exists():
        try:
            ao_tex = nt.nodes.new("ShaderNodeTexImage")
            ao_img = bpy.data.images.load(str(ao_path), check_existing=False)
            ao_img.colorspace_settings.name = "Non-Color"
            ao_tex.image = ao_img
            # Check if built-in glTF Material Output node group exists in exporter
            ng = bpy.data.node_groups.get("glTF Material Output")
            if ng is None:
                ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
                ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            grp = nt.nodes.new("ShaderNodeGroup")
            grp.node_tree = ng
            nt.links.new(ao_tex.outputs["Color"], grp.inputs["Occlusion"])
        except Exception:
            pass

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat


def _match_high_low_pairs(
    hi_objs: list[bpy.types.Object],
    lo_objs: list[bpy.types.Object],
) -> list[tuple[bpy.types.Object, bpy.types.Object]]:
    if len(hi_objs) == 1 and len(lo_objs) == 1:
        return [(hi_objs[0], lo_objs[0])]
    pairs: list[tuple[bpy.types.Object, bpy.types.Object]] = []
    used_hi: set[str] = set()
    # First match by exact name or stripped suffix
    for lo in lo_objs:
        base_lo = lo.name.split(".")[0].lower()
        found = next((h for h in hi_objs if h.name not in used_hi and h.name == lo.name), None)
        if found is None:
            found = next((h for h in hi_objs if h.name not in used_hi and h.name.split(".")[0].lower() == base_lo), None)
        if found is not None:
            pairs.append((found, lo))
            used_hi.add(found.name)
    # Fallback: match remaining by nearest world bbox center
    rem_lo = [lo for lo in lo_objs if lo not in [p[1] for p in pairs]]
    for lo in rem_lo:
        lc = _world_bbox_of_objects([lo])[0] * 0.5 + _world_bbox_of_objects([lo])[1] * 0.5
        cand = [h for h in hi_objs if h.name not in used_hi]
        if not cand:
            break
        best = min(cand, key=lambda h: ((_world_bbox_of_objects([h])[0] * 0.5 + _world_bbox_of_objects([h])[1] * 0.5) - lc).length)
        pairs.append((best, lo))
        used_hi.add(best.name)
    return pairs


def bake_high_to_low_maps(
    high_glb_path: str,
    low_uv_glb_path: str,
    output_dir: str,
    *,
    exported_baked_glb_path: str = "",
    resolution: int = 2048,
    padding_px: int = 8,
    cage_extrusion_ratio: float = 0.012,
    max_ray_distance_ratio: float = 0.035,
    ao_distance_ratio: float = 0.14,
    cavity_distance_ratio: float = 0.018,
    ao_samples: int = 32,
    prefer_gpu: bool = True,
    retry_miss_threshold: float = 0.015,
    component_id_prefix: str = "",
    adaptive_cage: bool = False,
) -> dict[str, Any]:
    """Bake Normal, AO, Curvature, Cavity, Component ID, Position EXR & Normal EXR with isolated pairs."""
    t0 = time.perf_counter()
    _clear_scene_clean()
    scene = bpy.context.scene
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    hi_path = Path(high_glb_path).resolve()
    lo_path = Path(low_uv_glb_path).resolve()
    if not hi_path.exists() or not lo_path.exists():
        raise FileNotFoundError(f"Bake input missing: hi={hi_path.exists()} lo={lo_path.exists()}")

    # Import high-poly master (merge_vertices=True for smooth un-split master normals)
    geometry_ops.import_model(str(hi_path), merge_vertices=True, import_shading="NORMALS")
    hi_objs = list(geometry_ops.get_mesh_objects())
    hi_names_set = {o.name for o in hi_objs}
    for o in hi_objs:
        geometry_ops.set_smooth_shading(o)

    # Import UV-mapped proxy (merge_vertices=False to preserve exact xatlas seam vertices & UVs!)
    geometry_ops.import_model(str(lo_path), merge_vertices=False, import_shading="NORMALS")
    lo_objs = [o for o in geometry_ops.get_mesh_objects() if o.name not in hi_names_set]
    empties = [o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.name.startswith("Socket_")]

    pairs = _match_high_low_pairs(hi_objs, lo_objs)
    if not pairs:
        raise ValueError("Failed to match high-poly and low-poly objects for baking.")

    device_used = _configure_cycles_device(scene, prefer_gpu=prefer_gpu)
    fallback_triggered = False

    def _run_bake_op(**kwargs: Any) -> None:
        nonlocal device_used, fallback_triggered
        try:
            bpy.ops.object.bake(**kwargs)
        except Exception:
            if device_used != "CPU":
                scene.cycles.device = "CPU"
                device_used = "CPU"
                fallback_triggered = True
                bpy.ops.object.bake(**kwargs)
            else:
                raise

    _, _, global_diag = _world_bbox_of_objects(hi_objs)
    # Hide unused empties from render
    for em in empties:
        em.hide_render = True

    component_results: list[dict[str, Any]] = []
    # Deduplicate low empties created during double import (keep proxy's Socket_* empties only)
    for idx, (hi, lo) in enumerate(pairs):
        comp_tok = _sanitize_file_token(component_id_prefix or lo.name)
        comp_dir = out_root / comp_tok if len(pairs) > 1 else out_root
        comp_dir.mkdir(parents=True, exist_ok=True)
        _, _, comp_diag = _world_bbox_of_objects([lo])
        local_diag = max(comp_diag, global_diag * 0.15)

        cage_ext = max(1e-5, local_diag * float(cage_extrusion_ratio))
        max_ray = max(cage_ext * 1.5, local_diag * float(max_ray_distance_ratio))
        ao_dist = max(1e-4, local_diag * float(ao_distance_ratio))
        cav_dist = max(1e-4, local_diag * float(cavity_distance_ratio))

        # STRICT COMPONENT ISOLATION: hide every other mesh object during this pair's bake
        for o in hi_objs + lo_objs:
            o.hide_render = (o not in (hi, lo))
            o.hide_viewport = False

        # Ensure low has active UV layer & working bake material
        if not lo.data.uv_layers:
            raise ValueError(f"Low-poly proxy object '{lo.name}' has no UV layer.")
        work_mat = bpy.data.materials.new(name=f"_ForgeWorkBake_{idx}")
        _ensure_node_tree(work_mat)
        lo.data.materials.clear()
        lo.data.materials.append(work_mat)

        # Save white emit helper materials
        mat_white = _make_emit_solid_mat(f"_ForgeWhite_{idx}", (1.0, 1.0, 1.0, 1.0))
        mat_curv = _make_emit_curvature_mat(f"_ForgeCurv_{idx}")
        mat_cav = _make_emit_cavity_mat(f"_ForgeCav_{idx}", distance=cav_dist, samples=min(24, max(8, ao_samples // 2)))
        mat_cid = _make_emit_solid_mat(f"_ForgeCID_{idx}", _deterministic_component_color(idx))
        mat_pos = _make_emit_world_pos_mat(f"_ForgePos_{idx}")
        mat_nrm = _make_emit_world_normal_mat(f"_ForgeNrm_{idx}")

        def _set_hi_mat(m: bpy.types.Material) -> None:
            hi.data.materials.clear()
            hi.data.materials.append(m)

        # Build UV island occupancy raster (proxy self-bake white, margin=0)
        lo_isl_img = _make_bake_target_image(f"_isl_{idx}", resolution, alpha=True, float_buffer=False)
        _set_hi_mat(mat_white)
        lo.data.materials[0] = mat_white
        _set_active_bake_node(mat_white, lo_isl_img)
        geometry_ops.ensure_object_mode()
        geometry_ops.deselect_all()
        lo.select_set(True)
        bpy.context.view_layer.objects.active = lo
        scene.cycles.samples = 1
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.use_clear = True
        scene.render.bake.margin = 0
        _run_bake_op(type="EMIT")
        lo.data.materials[0] = work_mat

        # Coverage check + bounded 1 retry with expanded cage extrusion
        retry_count = 0
        best_cov_ratio = -1.0
        best_cov_stats = (0, 0, 0, 1.0)
        best_cage_ext = cage_ext
        best_max_ray = max_ray
        cov_img = _make_bake_target_image(f"_cov_{idx}", resolution, alpha=True, float_buffer=False)
        _set_hi_mat(mat_white)

        for attempt in range(2):
            cur_ext = cage_ext if attempt == 0 else cage_ext * 1.65
            cur_ray = max_ray if attempt == 0 else max_ray * 1.75
            cage_obj = _make_smooth_cage(lo, cur_ext, adaptive_cage=adaptive_cage)
            try:
                cage_obj.hide_render = True
                _set_active_bake_node(work_mat, cov_img)
                geometry_ops.deselect_all()
                hi.select_set(True)
                lo.select_set(True)
                bpy.context.view_layer.objects.active = lo
                scene.cycles.samples = 1
                scene.render.bake.use_selected_to_active = True
                scene.render.bake.use_cage = True
                scene.render.bake.cage_object = cage_obj
                scene.render.bake.cage_extrusion = cur_ext
                scene.render.bake.max_ray_distance = cur_ray
                scene.render.bake.use_clear = True
                scene.render.bake.margin = 0
                _run_bake_op(type="EMIT")
                isl_cnt, hit_cnt, miss_cnt, miss_ratio = _coverage_stats(cov_img, lo_isl_img)
                cov_ratio = 1.0 - miss_ratio
                if cov_ratio > best_cov_ratio:
                    best_cov_ratio = cov_ratio
                    best_cov_stats = (isl_cnt, hit_cnt, miss_cnt, miss_ratio)
                    best_cage_ext = cur_ext
                    best_max_ray = cur_ray
                if miss_ratio <= retry_miss_threshold:
                    break
                retry_count += 1
            finally:
                scene.render.bake.cage_object = None
                bpy.data.objects.remove(cage_obj, do_unlink=True)

        # Safety guard: if GPU bake returned suspiciously low coverage, retry coverage on CPU
        if device_used != "CPU" and best_cov_ratio < 0.85:
            scene.cycles.device = "CPU"
            device_used = "CPU"
            fallback_triggered = True
            cage_fb = _make_smooth_cage(lo, best_cage_ext, adaptive_cage=adaptive_cage)
            try:
                cage_fb.hide_render = True
                _set_active_bake_node(work_mat, cov_img)
                geometry_ops.deselect_all()
                hi.select_set(True)
                lo.select_set(True)
                bpy.context.view_layer.objects.active = lo
                scene.cycles.samples = 1
                scene.render.bake.use_selected_to_active = True
                scene.render.bake.use_cage = True
                scene.render.bake.cage_object = cage_fb
                scene.render.bake.cage_extrusion = best_cage_ext
                scene.render.bake.max_ray_distance = best_max_ray
                scene.render.bake.use_clear = True
                scene.render.bake.margin = 0
                bpy.ops.object.bake(type="EMIT")
                isl_cnt, hit_cnt, miss_cnt, miss_ratio = _coverage_stats(cov_img, lo_isl_img)
                best_cov_ratio = 1.0 - miss_ratio
                best_cov_stats = (isl_cnt, hit_cnt, miss_cnt, miss_ratio)
                retry_count += 1
            finally:
                scene.render.bake.cage_object = None
                bpy.data.objects.remove(cage_fb, do_unlink=True)

        cov_path = comp_dir / "coverage_mask.png"
        isl_path = comp_dir / "uv_island_mask.png"
        _save_image_raw(scene, cov_img, cov_path, file_format="PNG", color_depth="8", color_mode="RGBA")
        _save_image_raw(scene, lo_isl_img, isl_path, file_format="PNG", color_depth="8", color_mode="RGBA")

        # Bake final maps using best smooth cage
        cage_final = _make_smooth_cage(lo, best_cage_ext, adaptive_cage=adaptive_cage)
        maps_out: dict[str, str] = {
            "coverage_mask": str(cov_path),
            "uv_island_mask": str(isl_path),
        }
        try:
            cage_final.hide_render = True
            geometry_ops.deselect_all()
            hi.select_set(True)
            lo.select_set(True)
            bpy.context.view_layer.objects.active = lo
            scene.render.bake.use_selected_to_active = True
            scene.render.bake.use_cage = True
            scene.render.bake.cage_object = cage_final
            scene.render.bake.cage_extrusion = best_cage_ext
            scene.render.bake.max_ray_distance = best_max_ray
            scene.render.bake.use_clear = True
            scene.render.bake.margin = int(padding_px)
            scene.render.bake.margin_type = "ADJACENT_FACES"

            # 1. Tangent-space Normal (OpenGL +X/+Y/+Z -> native Godot 4.x!)
            nrm_img = _make_bake_target_image(f"_nrm_{idx}", resolution, alpha=False, float_buffer=True)
            _set_active_bake_node(work_mat, nrm_img)
            scene.cycles.samples = 1
            scene.render.bake.normal_space = "TANGENT"
            scene.render.bake.normal_r = "POS_X"
            scene.render.bake.normal_g = "POS_Y"
            scene.render.bake.normal_b = "POS_Z"
            _run_bake_op(type="NORMAL")
            nrm_path = comp_dir / "normal_tangent.png"
            _save_image_raw(scene, nrm_img, nrm_path, file_format="PNG", color_depth="16", color_mode="RGB")
            maps_out["normal_tangent"] = str(nrm_path)
            bpy.data.images.remove(nrm_img)

            # 2. Ambient Occlusion (isolated component — zero closed-lid shadow bleed!)
            ao_img = _make_bake_target_image(f"_ao_{idx}", resolution, alpha=False, float_buffer=True)
            _set_active_bake_node(work_mat, ao_img)
            scene.cycles.samples = int(ao_samples)
            # Configure world AO distance via cavity/AO shader emit for deterministic distance control
            ao_mat = _make_emit_cavity_mat(f"_ForgeAO_{idx}", distance=ao_dist, samples=min(32, max(8, ao_samples)))
            _set_hi_mat(ao_mat)
            _run_bake_op(type="EMIT")
            ao_path = comp_dir / "ao.png"
            _save_image_raw(scene, ao_img, ao_path, file_format="PNG", color_depth="16", color_mode="BW")
            maps_out["ao"] = str(ao_path)
            bpy.data.images.remove(ao_img)

            # 3. Curvature (Pointiness emit)
            curv_img = _make_bake_target_image(f"_curv_{idx}", resolution, alpha=False, float_buffer=True)
            _set_active_bake_node(work_mat, curv_img)
            _set_hi_mat(mat_curv)
            scene.cycles.samples = 1
            _run_bake_op(type="EMIT")
            curv_path = comp_dir / "curvature.png"
            _save_image_raw(scene, curv_img, curv_path, file_format="PNG", color_depth="16", color_mode="BW")
            maps_out["curvature"] = str(curv_path)
            bpy.data.images.remove(curv_img)

            # 4. Cavity (short-radius crevice AO)
            cav_img = _make_bake_target_image(f"_cav_{idx}", resolution, alpha=False, float_buffer=True)
            _set_active_bake_node(work_mat, cav_img)
            _set_hi_mat(mat_cav)
            scene.cycles.samples = max(8, ao_samples // 2)
            _run_bake_op(type="EMIT")
            cav_path = comp_dir / "cavity.png"
            _save_image_raw(scene, cav_img, cav_path, file_format="PNG", color_depth="16", color_mode="BW")
            maps_out["cavity"] = str(cav_path)
            bpy.data.images.remove(cav_img)

            # 5. Geometric Component ID mask (NOT invented semantic materials)
            cid_img = _make_bake_target_image(f"_cid_{idx}", resolution, alpha=False, float_buffer=False)
            _set_active_bake_node(work_mat, cid_img)
            _set_hi_mat(mat_cid)
            scene.cycles.samples = 1
            _run_bake_op(type="EMIT")
            cid_path = comp_dir / "component_id.png"
            _save_image_raw(scene, cid_img, cid_path, file_format="PNG", color_depth="8", color_mode="RGB")
            maps_out["component_id"] = str(cid_path)
            bpy.data.images.remove(cid_img)

            # 6. UV-space World Position (32-bit float EXR for Phase 5A.2 ref projection)
            pos_img = _make_bake_target_image(f"_pos_{idx}", resolution, alpha=True, float_buffer=True)
            _set_active_bake_node(work_mat, pos_img)
            _set_hi_mat(mat_pos)
            scene.cycles.samples = 1
            _run_bake_op(type="EMIT")
            pos_path = comp_dir / "position_ws.exr"
            _save_image_raw(scene, pos_img, pos_path, file_format="OPEN_EXR", color_depth="32", color_mode="RGBA")
            maps_out["position_ws_exr"] = str(pos_path)
            bpy.data.images.remove(pos_img)

            # 7. UV-space World Normal (32-bit float EXR for Phase 5A.2 ref projection)
            wnrm_img = _make_bake_target_image(f"_wnrm_{idx}", resolution, alpha=True, float_buffer=True)
            _set_active_bake_node(work_mat, wnrm_img)
            _set_hi_mat(mat_nrm)
            scene.cycles.samples = 1
            _run_bake_op(type="EMIT")
            wnrm_path = comp_dir / "normal_ws.exr"
            _save_image_raw(scene, wnrm_img, wnrm_path, file_format="OPEN_EXR", color_depth="32", color_mode="RGBA")
            maps_out["normal_ws_exr"] = str(wnrm_path)
            bpy.data.images.remove(wnrm_img)
        finally:
            scene.render.bake.cage_object = None
            bpy.data.objects.remove(cage_final, do_unlink=True)
            bpy.data.images.remove(cov_img)
            bpy.data.images.remove(lo_isl_img)

        # Bind clean glTF-compatible material (normal + AO) onto proxy object
        _attach_gltf_normal_ao_material(lo, f"Mat_{comp_tok}", Path(maps_out["normal_tangent"]), Path(maps_out["ao"]))

        isl_cnt, hit_cnt, miss_cnt, miss_ratio = best_cov_stats
        component_results.append(
            {
                "component_name": lo.name,
                "high_object_name": hi.name,
                "component_dir": str(comp_dir),
                "resolution": int(resolution),
                "padding_px": int(padding_px),
                "cage_extrusion": round(best_cage_ext, 6),
                "max_ray_distance": round(best_max_ray, 6),
                "ao_distance": round(ao_dist, 6),
                "cavity_distance": round(cav_dist, 6),
                "uv_island_pixels": isl_cnt,
                "hit_pixels": hit_cnt,
                "missed_ray_pixels": miss_cnt,
                "coverage_pct": round(100.0 * (1.0 - miss_ratio), 3),
                "missed_ray_pct": round(100.0 * miss_ratio, 3),
                "retry_count": retry_count,
                "component_id_color_rgba": list(_deterministic_component_color(idx)),
                "maps": maps_out,
            }
        )

    # Export baked normal-mapped proxy GLB preserving exact triangulation, split normals & MikkTSpace tangents
    out_glb = ""
    if exported_baked_glb_path:
        glb_p = Path(exported_baked_glb_path).resolve()
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        geometry_ops.ensure_object_mode()
        geometry_ops.deselect_all()
        for lo in lo_objs:
            lo.hide_render = False
            lo.hide_viewport = False
            lo.select_set(True)
        for em in empties:
            em.hide_render = False
            em.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_p),
            export_format="GLB",
            use_selection=True,
            export_apply=False,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_extras=True,
            export_image_format="AUTO",
        )
        out_glb = str(glb_p)

    return {
        "device_used": device_used,
        "gpu_to_cpu_fallback": fallback_triggered,
        "resolution": int(resolution),
        "padding_px": int(padding_px),
        "ao_samples": int(ao_samples),
        "component_count": len(component_results),
        "components": component_results,
        "exported_baked_glb": out_glb,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def _make_uv_checker_material(name: str = "_ForgeProof_UVChecker") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.55

    # Crisp procedural high-contrast color UV checker image
    img = bpy.data.images.get("_ForgeUVCheckerImg")
    if img is None:
        sz = 1024
        img = bpy.data.images.new("_ForgeUVCheckerImg", width=sz, height=sz, alpha=False)
        px = [0.0] * (sz * sz * 4)
        grid = 16
        cell = sz // grid
        quad_colors = (
            (0.20, 0.52, 0.85),  # blue
            (0.24, 0.72, 0.45),  # green
            (0.88, 0.54, 0.18),  # amber
            (0.72, 0.30, 0.62),  # magenta
        )
        for y in range(sz):
            gy = y // cell
            border_y = (y % cell) < 2 or (y % cell) >= cell - 2
            for x in range(sz):
                gx = x // cell
                border_x = (x % cell) < 2 or (x % cell) >= cell - 2
                idx = (y * sz + x) * 4
                if border_x or border_y:
                    r, g, b = 0.08, 0.09, 0.11
                else:
                    light = ((gx + gy) % 2) == 0
                    qr = (gx // 8) + 2 * (gy // 8)
                    cr, cg, cb = quad_colors[qr % 4]
                    if light:
                        r, g, b = 0.72 * cr + 0.28, 0.72 * cg + 0.28, 0.72 * cb + 0.28
                    else:
                        r, g, b = 0.48 * cr + 0.08, 0.48 * cg + 0.08, 0.48 * cb + 0.08
                px[idx] = r
                px[idx + 1] = g
                px[idx + 2] = b
                px[idx + 3] = 1.0
        img.pixels.foreach_set(px)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_vertex_color_heat_material(name: str = "_ForgeProof_DistHeat", attr_name: str = "DistHeat") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attr_name
    nt.links.new(attr.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _make_normal_ao_proof_material(
    name: str,
    normal_path: str = "",
    ao_path: str = "",
    use_ao: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.46
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.48
    base_col = (0.58, 0.59, 0.62, 1.0)
    if use_ao and ao_path and Path(ao_path).exists():
        ao_tex = nt.nodes.new("ShaderNodeTexImage")
        ao_img = bpy.data.images.load(str(Path(ao_path).resolve()), check_existing=False)
        ao_img.colorspace_settings.name = "Non-Color"
        ao_tex.image = ao_img
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.85
        mix.inputs[6].default_value = base_col
        nt.links.new(ao_tex.outputs["Color"], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = base_col
    if normal_path and Path(normal_path).exists():
        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_img = bpy.data.images.load(str(Path(normal_path).resolve()), check_existing=False)
        n_img.colorspace_settings.name = "Non-Color"
        n_tex.image = n_img
        n_map = nt.nodes.new("ShaderNodeNormalMap")
        n_map.space = "TANGENT"
        n_map.inputs["Strength"].default_value = 1.0
        nt.links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
        nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _setup_studio_lights(
    scene: bpy.types.Scene,
    target: Vector,
    dist: float,
    lighting_env: str = "neutral_studio",
) -> list[bpy.types.Object]:
    """Configure lighting environment (neutral_calibrated, neutral_studio, warm_outdoor, dramatic_rim)."""
    _ = target, dist
    if lighting_env == "neutral_studio":
        return inspection_render._setup_studio_lighting(scene, scene.collection)

    created: list[bpy.types.Object] = []
    if lighting_env == "neutral_calibrated":
        # Calibrated soft neutral studio rig matched to Godot 4.7.2 AgX neutral sky-IBL rig.
        # Lower key elevation (34 deg) and wider angular diameter soften brow/socket shadows.
        rig = (
            (1.45, (56.0, 0.0, 32.0), (1.0, 0.99, 0.98)),   # Soft Key (~34 deg elev)
            (0.68, (62.0, 0.0, -45.0), (0.96, 0.98, 1.0)),  # Soft Fill (~28 deg elev)
            (0.55, (64.0, 0.0, 152.0), (0.99, 0.99, 1.0)),  # Rim separation (~26 deg elev)
        )
    elif lighting_env == "warm_outdoor":
        # Golden key sun + cool sky hemisphere fill + warm ground bounce
        rig = (
            (2.15, (42.0, 0.0, 38.0), (1.0, 0.87, 0.68)),   # Warm afternoon sun key
            (0.62, (28.0, 0.0, -135.0), (0.64, 0.78, 1.0)), # Cool sky fill
            (0.38, (64.0, 0.0, 155.0), (0.88, 0.92, 1.0)),  # Soft sky rim
            (0.26, (145.0, 0.0, 0.0), (0.82, 0.74, 0.60)),  # Warm ground bounce
        )
    elif lighting_env == "dramatic_rim":
        # High-contrast studio rig emphasizing metallic/roughness specular separation
        rig = (
            (1.65, (55.0, 0.0, 52.0), (0.86, 0.92, 1.0)),   # Cool crisp key
            (0.24, (50.0, 0.0, -48.0), (0.68, 0.76, 0.95)), # Deep shadow fill
            (2.30, (70.0, 0.0, 148.0), (1.0, 0.82, 0.58)),  # Strong warm rim
            (1.45, (68.0, 0.0, -142.0), (0.62, 0.82, 1.0)), # Strong cool counter-rim
            (0.12, (140.0, 0.0, 0.0), (0.75, 0.78, 0.85)),  # Faint bounce
        )
    else:
        return inspection_render._setup_studio_lighting(scene, scene.collection)

    for idx, (energy, rot_deg, col) in enumerate(rig):
        ldata = bpy.data.lights.new(name=f"_FP_Light_{lighting_env}_{idx}", type="SUN")
        ldata.energy = float(energy)
        ldata.color = col
        if lighting_env == "neutral_calibrated":
            ldata.angle = math.radians(22.0 if idx == 0 else (40.0 if idx == 1 else 30.0))
        else:
            ldata.angle = math.radians(14.0 if idx == 0 else 32.0)
        lobj = bpy.data.objects.new(name=f"_FP_Light_{lighting_env}_{idx}", object_data=ldata)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lobj)
        created.append(lobj)
    return created


def _spawn_calibration_swatches(scene: bpy.types.Scene, center: Vector, extent: float) -> list[bpy.types.Object]:
    """Spawn 4 neutral calibration spheres (4% black, 18% gray, 90% white, chrome) along bottom-right edge."""
    r = extent * 0.042
    specs = (
        ("_CalBlack", (0.04, 0.04, 0.04, 1.0), 0.0, 0.85),
        ("_CalGray18", (0.18, 0.18, 0.18, 1.0), 0.0, 0.85),
        ("_CalWhite90", (0.90, 0.90, 0.90, 1.0), 0.0, 0.85),
        ("_CalChrome", (0.90, 0.90, 0.90, 1.0), 1.0, 0.15),
    )
    objs: list[bpy.types.Object] = []
    base_x = center.x + extent * 0.18
    base_y = center.y - extent * 0.18
    base_z = center.z - extent * 0.44
    for i, (nm, col, met, rgh) in enumerate(specs):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=r, location=(base_x + i * r * 2.4, base_y, base_z))
        o = bpy.context.active_object
        o.name = nm
        geometry_ops.set_smooth_shading(o)
        mat = bpy.data.materials.new(f"_Mat{nm}")
        nt = _ensure_node_tree(mat)
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Metallic"].default_value = met
        bsdf.inputs["Roughness"].default_value = rgh
        o.data.materials.clear()
        o.data.materials.append(mat)
        objs.append(o)
    return objs


def _get_or_create_gltf_output_group() -> bpy.types.NodeTree:
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp


def _load_image_cs(path_str: str, colorspace: str) -> bpy.types.Image | None:
    if not path_str:
        return None
    p = Path(path_str).resolve()
    if not p.exists():
        return None
    img = bpy.data.images.load(str(p), check_existing=False)
    img.colorspace_settings.name = colorspace
    return img


def _make_full_pbr_material(
    name: str,
    *,
    base_color_path: str = "",
    normal_path: str = "",
    orm_path: str = "",
    emission_path: str = "",
    preview_multiply_ao: bool = False,
    ao_preview_strength: float = 0.0,
    normal_strength: float = 1.0,
    use_normal_map: bool = True,
    use_orm_map: bool = True,
    specular_ior_level: float = 0.5,
) -> bpy.types.Material:
    """Build Blender 5.2 Principled BSDF + glTF Material Output (shared packed ORM R=AO G=Rough B=Metal)."""
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    im_base = _load_image_cs(base_color_path, "sRGB")
    im_norm = _load_image_cs(normal_path, "Non-Color") if use_normal_map else None
    im_orm = _load_image_cs(orm_path, "Non-Color") if use_orm_map else None
    im_emit = _load_image_cs(emission_path, "sRGB")

    tex_base = None
    if im_base is not None:
        tex_base = nt.nodes.new("ShaderNodeTexImage")
        tex_base.image = im_base
        tex_base.location = (-600, 300)

    tex_orm = None
    sep_orm = None
    if im_orm is not None:
        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = im_orm
        tex_orm.location = (-600, -40)
        sep_orm = nt.nodes.new("ShaderNodeSeparateColor")
        sep_orm.mode = "RGB"
        sep_orm.location = (-320, -40)
        nt.links.new(tex_orm.outputs["Color"], sep_orm.inputs["Color"])
        nt.links.new(sep_orm.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep_orm.outputs["Blue"], bsdf.inputs["Metallic"])

        if not preview_multiply_ao and ao_preview_strength <= 0.0:
            # Exact node group required for Blender 5.2 glTF 2.0 packed ORM occlusionTexture export!
            grp = _get_or_create_gltf_output_group()
            gn = nt.nodes.new("ShaderNodeGroup")
            gn.node_tree = grp
            gn.location = (0, -240)
            nt.links.new(sep_orm.outputs["Red"], gn.inputs["Occlusion"])

    eff_ao_fac = float(ao_preview_strength) if ao_preview_strength > 0.0 else (0.65 if preview_multiply_ao else 0.0)
    if tex_base is not None:
        if eff_ao_fac > 0.0 and sep_orm is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = max(0.0, min(1.0, eff_ao_fac))
            nt.links.new(tex_base.outputs["Color"], mix.inputs[6])
            nt.links.new(sep_orm.outputs["Red"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex_base.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.62, 0.62, 0.65, 1.0)

    if im_norm is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = im_norm
        tex_n.location = (-600, -380)
        nrm = nt.nodes.new("ShaderNodeNormalMap")
        nrm.space = "TANGENT"
        nrm.inputs["Strength"].default_value = float(normal_strength)
        nrm.location = (-280, -380)
        nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
        nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    if im_emit is not None:
        tex_e = nt.nodes.new("ShaderNodeTexImage")
        tex_e.image = im_emit
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def _make_unlit_image_material(name: str, image_path: str, colorspace: str = "sRGB") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    img = _load_image_cs(image_path, colorspace)
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (0.5, 0.0, 0.5, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def export_exr_to_raw_f32(exr_path: str, out_f32_path: str) -> dict[str, Any]:
    """Read a Blender-readable float32 EXR and write raw IEEE-754 float32 RGBA bytes (bottom-left origin)."""
    t0 = time.perf_counter()
    src = Path(exr_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"EXR not found: {src}")
    dst = Path(out_f32_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.load(str(src), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        buf = array.array("f", [0.0]) * (w * h * 4)
        img.pixels.foreach_get(buf)
        with dst.open("wb") as fh:
            buf.tofile(fh)
        mn = min(buf[0::4]) if buf else 0.0
        mx = max(buf[0::4]) if buf else 0.0
    finally:
        bpy.data.images.remove(img)
    return {
        "exr_path": str(src),
        "out_f32_path": str(dst),
        "width": w,
        "height": h,
        "channels": 4,
        "origin": "bottom_left",
        "size_bytes": int(dst.stat().st_size),
        "r_min": round(float(mn), 5),
        "r_max": round(float(mx), 5),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def _filter_mesh_by_clip_plane(
    obj: bpy.types.Object,
    origin: list[float],
    normal: list[float],
    keep_side: str = "positive",
    margin: float = 0.0,
) -> None:
    """Delete faces strictly outside a world-space plane on an isolated working copy."""
    o_vec = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    n_vec = Vector((float(normal[0]), float(normal[1]), float(normal[2]))).normalized()
    sign = 1.0 if keep_side == "positive" else -1.0
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        to_del = []
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            sd = (wc - o_vec).dot(n_vec) * sign
            if sd < -float(margin):
                to_del.append(f)
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()


def _filter_mesh_by_exclude_aabbs(
    obj: bpy.types.Object,
    exclude_aabbs: list[dict[str, Any]],
) -> None:
    """Delete faces whose world centroid lies inside any excluded AABB (e.g. cut_spec.protected_aabbs)."""
    if not exclude_aabbs:
        return
    mw = obj.matrix_world
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        to_del = []
        for f in bm.faces:
            wc = mw @ f.calc_center_median()
            for box in exclude_aabbs:
                bmin = box.get("min") or box.get("bounds_min")
                bmax = box.get("max") or box.get("bounds_max")
                if bmin and bmax and (
                    bmin[0] <= wc.x <= bmax[0]
                    and bmin[1] <= wc.y <= bmax[1]
                    and bmin[2] <= wc.z <= bmax[2]
                ):
                    to_del.append(f)
                    break
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()


def _keep_largest_island_bm(obj: bpy.types.Object) -> None:
    """Keep only the largest 3D-connected face island (drops stray clipped shoulder/armor chips).

    Welds connectivity via a spatial vertex-position hash so UV seams introduced by xatlas
    (which split bmesh edges/vertices) never fragment a single watertight head into separate islands.
    """
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        if not bm.faces:
            return
        # Map quantized 3D position -> list of face indices sharing that spatial vertex
        pos_to_faces: dict[tuple[int, int, int], list[int]] = {}
        face_keys: list[list[tuple[int, int, int]]] = []
        for f in bm.faces:
            keys: list[tuple[int, int, int]] = []
            for v in f.verts:
                k = (round(v.co.x * 10000.0), round(v.co.y * 10000.0), round(v.co.z * 10000.0))
                keys.append(k)
                pos_to_faces.setdefault(k, []).append(f.index)
            face_keys.append(keys)

        visited: set[int] = set()
        islands: list[list[int]] = []
        for f in bm.faces:
            fi = f.index
            if fi in visited:
                continue
            stack = [fi]
            visited.add(fi)
            comp: list[int] = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for k in face_keys[cur]:
                    for nf in pos_to_faces[k]:
                        if nf not in visited:
                            visited.add(nf)
                            stack.append(nf)
            islands.append(comp)
        if len(islands) <= 1:
            return
        islands.sort(key=len, reverse=True)
        keep_set = set(islands[0])
        to_del = [f for f in bm.faces if f.index not in keep_set]
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()


def render_projection_views(
    glb_path: str,
    output_dir: str,
    *,
    views: list[str] | None = None,
    resolution: int = 1024,
    clip_plane: dict[str, Any] | None = None,
    object_filter: list[str] | None = None,
    exclude_aabbs: list[dict[str, Any]] | None = None,
    keep_primary_island_only: bool = False,
    occluder_objects: list[str] | None = None,
    padding_factor: float = 1.12,
    include_pos_normal_maps: bool = False,
) -> dict[str, Any]:
    """Render exact float32 orthographic View-Z depth (.f32), binary silhouettes, and cameras.json."""
    t0 = time.perf_counter()
    _clear_scene_clean()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    geometry_ops.import_model(str(Path(glb_path).resolve()), merge_vertices=False, import_shading="NORMALS")
    all_meshes = geometry_ops.get_mesh_objects()
    if not all_meshes:
        raise ValueError(f"No mesh objects in {glb_path}")

    # Hide or filter objects if requested (e.g., per-component rigid chest projection)
    if object_filter:
        filt_lower = [s.lower() for s in object_filter]
        active_meshes = []
        for obj in all_meshes:
            match = any(fl in obj.name.lower() for fl in filt_lower)
            obj.hide_render = not match
            obj.hide_viewport = not match
            if match:
                active_meshes.append(obj)
        if not active_meshes:
            raise ValueError(f"object_filter {object_filter} matched no meshes in {glb_path}")
    else:
        active_meshes = list(all_meshes)

    # Optional world-space clip plane isolating dedicated component domain (e.g. fitted head above cut_spec)
    if clip_plane:
        cp_origin = list(clip_plane["origin"])
        cp_normal = list(clip_plane["normal"])
        cp_side = str(clip_plane.get("keep_side", "positive"))
        cp_margin = float(clip_plane.get("margin", 0.0))
        kept: list[bpy.types.Object] = []
        for obj in active_meshes:
            _filter_mesh_by_clip_plane(obj, cp_origin, cp_normal, keep_side=cp_side, margin=cp_margin)
            if len(obj.data.polygons) > 0:
                kept.append(obj)
            else:
                obj.hide_render = True
        active_meshes = kept
        if not active_meshes:
            raise ValueError(f"clip_plane {clip_plane} kept zero polygons.")

    if exclude_aabbs:
        kept_ex: list[bpy.types.Object] = []
        for obj in active_meshes:
            _filter_mesh_by_exclude_aabbs(obj, exclude_aabbs)
            if len(obj.data.polygons) > 0:
                kept_ex.append(obj)
            else:
                obj.hide_render = True
        active_meshes = kept_ex
        if not active_meshes:
            raise ValueError("exclude_aabbs kept zero polygons.")

    if keep_primary_island_only:
        for obj in active_meshes:
            _keep_largest_island_bm(obj)

    # Optional removable attachment occluder meshes (rendered from exact same camera framing!)
    occ_meshes: list[bpy.types.Object] = []
    if occluder_objects:
        occ_lower = [s.lower() for s in occluder_objects]
        for obj in all_meshes:
            if any(ol in obj.name.lower() for ol in occ_lower):
                occ_meshes.append(obj)

    # Compute tight world-space bounds of active geometry vertices
    mn = Vector((float("inf"), float("inf"), float("inf")))
    mx = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in active_meshes:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wc = mw @ v.co
            mn.x = min(mn.x, wc.x); mn.y = min(mn.y, wc.y); mn.z = min(mn.z, wc.z)
            mx.x = max(mx.x, wc.x); mx.y = max(mx.y, wc.y); mx.z = max(mx.z, wc.z)
    center = (mn + mx) * 0.5
    half_max = max(abs(mx.x - center.x), abs(mx.y - center.y), abs(mx.z - center.z), 1e-4)
    extent = max(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z, 0.05)
    dist = max(extent, 2.0 * half_max) * 2.5
    ortho_scale = (2.0 * half_max * float(padding_factor)) if include_pos_normal_maps else (extent * float(padding_factor))

    # Build linear View-Z Depth emission shader (outputs EXACT metric depth in Red channel; 0.0 on miss via world!)
    depth_mat = bpy.data.materials.new("_ProjDepthMat")
    dnt = _ensure_node_tree(depth_mat)
    dnt.nodes.clear()
    dout = dnt.nodes.new("ShaderNodeOutputMaterial")
    dem = dnt.nodes.new("ShaderNodeEmission")
    cam_data_node = dnt.nodes.new("ShaderNodeCameraData")
    comb = dnt.nodes.new("ShaderNodeCombineColor")
    comb.mode = "RGB"
    dnt.links.new(cam_data_node.outputs["View Z Depth"], comb.inputs["Red"])
    dnt.links.new(cam_data_node.outputs["View Z Depth"], comb.inputs["Green"])
    dnt.links.new(cam_data_node.outputs["View Z Depth"], comb.inputs["Blue"])
    dnt.links.new(comb.outputs["Color"], dem.inputs["Color"])
    dnt.links.new(dem.outputs["Emission"], dout.inputs["Surface"])

    pos_mat = None
    nrm_mat = None
    if include_pos_normal_maps:
        # Normalized object-centered position: ((pos - center) / (2 * half_max)) + 0.5 -> [0, 1]
        pos_mat = bpy.data.materials.new("_ProjPosNormMat")
        pnt = _ensure_node_tree(pos_mat)
        pnt.nodes.clear()
        pout = pnt.nodes.new("ShaderNodeOutputMaterial")
        pem = pnt.nodes.new("ShaderNodeEmission")
        pgeom = pnt.nodes.new("ShaderNodeNewGeometry")
        psub = pnt.nodes.new("ShaderNodeVectorMath")
        psub.operation = "SUBTRACT"
        psub.inputs[1].default_value = (float(center.x), float(center.y), float(center.z))
        pmul = pnt.nodes.new("ShaderNodeVectorMath")
        pmul.operation = "SCALE"
        pmul.inputs["Scale"].default_value = 1.0 / (2.0 * float(half_max))
        padd = pnt.nodes.new("ShaderNodeVectorMath")
        padd.operation = "ADD"
        padd.inputs[1].default_value = (0.5, 0.5, 0.5)
        pnt.links.new(pgeom.outputs["Position"], psub.inputs[0])
        pnt.links.new(psub.outputs["Vector"], pmul.inputs[0])
        pnt.links.new(pmul.outputs["Vector"], padd.inputs[0])
        pnt.links.new(padd.outputs["Vector"], pem.inputs["Color"])
        pnt.links.new(pem.outputs["Emission"], pout.inputs["Surface"])

        # World-space normal: normal * 0.5 + 0.5 -> [0, 1] (matches MV-Adapter official encoding!)
        nrm_mat = bpy.data.materials.new("_ProjNormalMat")
        nnt = _ensure_node_tree(nrm_mat)
        nnt.nodes.clear()
        nout = nnt.nodes.new("ShaderNodeOutputMaterial")
        nem = nnt.nodes.new("ShaderNodeEmission")
        ngeom = nnt.nodes.new("ShaderNodeNewGeometry")
        nmul = nnt.nodes.new("ShaderNodeVectorMath")
        nmul.operation = "SCALE"
        nmul.inputs["Scale"].default_value = 0.5
        nadd = nnt.nodes.new("ShaderNodeVectorMath")
        nadd.operation = "ADD"
        nadd.inputs[1].default_value = (0.5, 0.5, 0.5)
        nnt.links.new(ngeom.outputs["Normal"], nmul.inputs[0])
        nnt.links.new(nmul.outputs["Vector"], nadd.inputs[0])
        nnt.links.new(nadd.outputs["Vector"], nem.inputs["Color"])
        nnt.links.new(nem.outputs["Emission"], nout.inputs["Surface"])

    for obj in active_meshes:
        obj.data.materials.clear()
        obj.data.materials.append(depth_mat)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    _configure_cycles_device(scene, prefer_gpu=True)
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.filter_width = 0.01  # crisp non-blurred silhouette/depth edges!
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = scene.world or bpy.data.worlds.new("_ProjWorld")
    scene.world = world
    wnt = getattr(world, "node_tree", None)
    if wnt is None:
        world.use_nodes = True
        wnt = world.node_tree
    bg = next((n for n in wnt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0

    cam_data = bpy.data.cameras.new("_ProjCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.001
    cam_data.clip_end = dist * 20.0
    cam_obj = bpy.data.objects.new("_ProjCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    view_list = list(views or ["front", "back", "left", "right"])
    cameras_meta: dict[str, Any] = {}
    depth_f32_paths: dict[str, str] = {}
    sil_png_paths: dict[str, str] = {}

    for vname in view_list:
        pos, euler = inspection_render._view_pose(vname, center, dist)
        cam_obj.location = pos
        if euler is not None:
            cam_obj.rotation_euler = euler
        else:
            cam_obj.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()

        mw = cam_obj.matrix_world.copy()
        mwi = mw.inverted()
        view_dir_ws = (pos - center).normalized()  # vector pointing FROM surface TO camera

        exr_tmp = out_dir / f"_tmp_depth_{vname}.exr"
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = str(exr_tmp)
        bpy.ops.render.render(write_still=True)

        # Convert exact EXR to raw float32 RGBA (R=ViewZ, G=ViewZ, B=ViewZ, A=hit mask 0/1) & binary silhouette PNG
        f32_path = out_dir / f"depth_{vname}.f32"
        sil_path = out_dir / f"silhouette_{vname}.png"
        exr_img = bpy.data.images.load(str(exr_tmp), check_existing=False)
        try:
            w, h = int(exr_img.size[0]), int(exr_img.size[1])
            buf = array.array("f", [0.0]) * (w * h * 4)
            exr_img.pixels.foreach_get(buf)
            with f32_path.open("wb") as fh:
                buf.tofile(fh)

            sil_img = bpy.data.images.new(f"_Sil_{vname}", width=w, height=h, alpha=False)
            try:
                sil_buf = array.array("f", [0.0]) * (w * h * 4)
                for i in range(0, w * h * 4, 4):
                    m = 1.0 if buf[i + 3] > 0.5 else 0.0
                    sil_buf[i] = m
                    sil_buf[i + 1] = m
                    sil_buf[i + 2] = m
                    sil_buf[i + 3] = 1.0
                sil_img.pixels.foreach_set(sil_buf)
                scene.render.image_settings.file_format = "PNG"
                scene.render.image_settings.color_depth = "8"
                scene.render.image_settings.color_mode = "RGB"
                sil_img.save_render(filepath=str(sil_path), scene=scene)
            finally:
                bpy.data.images.remove(sil_img)
        finally:
            bpy.data.images.remove(exr_img)
            try:
                exr_tmp.unlink()
            except OSError:
                pass

        depth_f32_paths[vname] = str(f32_path)
        sil_png_paths[vname] = str(sil_path)
        occ_mask_path_str = ""
        if occ_meshes:
            # Render exact orthographic View-Z depth & silhouette of mounted removable attachment(s)
            # from the EXACT same camera, and mask ONLY where the attachment is actually in front
            # of the host surface (prevents front attachments from punching ghost holes on back walls!).
            prev_hide = {o: o.hide_render for o in all_meshes}
            for o in all_meshes:
                o.hide_render = True
            for o in occ_meshes:
                o.hide_render = False
                o.data.materials.clear()
                o.data.materials.append(depth_mat)
            occ_exr_tmp = out_dir / f"_tmp_occ_{vname}.exr"
            scene.render.image_settings.file_format = "OPEN_EXR"
            scene.render.image_settings.color_depth = "32"
            scene.render.image_settings.color_mode = "RGBA"
            scene.render.filepath = str(occ_exr_tmp)
            bpy.ops.render.render(write_still=True)
            occ_png = out_dir / f"occluder_mask_{vname}.png"
            o_img = bpy.data.images.load(str(occ_exr_tmp), check_existing=False)
            depth_eps = 0.005 * extent
            try:
                ow, oh = int(o_img.size[0]), int(o_img.size[1])
                obuf = array.array("f", [0.0]) * (ow * oh * 4)
                o_img.pixels.foreach_get(obuf)
                osil = bpy.data.images.new(f"_OccSil_{vname}", width=ow, height=oh, alpha=False)
                try:
                    osb = array.array("f", [0.0]) * (ow * oh * 4)
                    for i in range(0, ow * oh * 4, 4):
                        occ_hit = obuf[i + 3] > 0.5
                        host_hit = buf[i + 3] > 0.5
                        # Mask ONLY when occluder hits AND host is empty or strictly behind occluder
                        m = 1.0 if (occ_hit and ((not host_hit) or (obuf[i] < buf[i] + depth_eps))) else 0.0
                        osb[i] = m; osb[i + 1] = m; osb[i + 2] = m; osb[i + 3] = 1.0
                    osil.pixels.foreach_set(osb)
                    scene.render.image_settings.file_format = "PNG"
                    scene.render.image_settings.color_depth = "8"
                    scene.render.image_settings.color_mode = "RGB"
                    osil.save_render(filepath=str(occ_png), scene=scene)
                finally:
                    bpy.data.images.remove(osil)
            finally:
                bpy.data.images.remove(o_img)
                try:
                    occ_exr_tmp.unlink()
                except OSError:
                    pass
            occ_mask_path_str = str(occ_png)
            for o, h_state in prev_hide.items():
                o.hide_render = h_state

        pos_png_str = ""
        nrm_png_str = ""
        if include_pos_normal_maps and pos_mat is not None and nrm_mat is not None:
            # Render opaque neutral-gray 0.5 background matching MV-Adapter's official conditioning tensor
            prev_trans = scene.render.film_transparent
            prev_bg_c = tuple(bg.inputs["Color"].default_value) if bg is not None else (0.0, 0.0, 0.0, 1.0)
            prev_bg_s = float(bg.inputs["Strength"].default_value) if bg is not None else 0.0
            try:
                scene.render.film_transparent = False
                if bg is not None:
                    bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
                    bg.inputs["Strength"].default_value = 1.0
                scene.render.image_settings.file_format = "PNG"
                scene.render.image_settings.color_depth = "8"
                scene.render.image_settings.color_mode = "RGB"

                for obj in active_meshes:
                    obj.data.materials.clear()
                    obj.data.materials.append(pos_mat)
                pos_out = out_dir / f"pos_{vname}.png"
                scene.render.filepath = str(pos_out)
                bpy.ops.render.render(write_still=True)
                pos_png_str = str(pos_out)

                for obj in active_meshes:
                    obj.data.materials.clear()
                    obj.data.materials.append(nrm_mat)
                nrm_out = out_dir / f"normal_{vname}.png"
                scene.render.filepath = str(nrm_out)
                bpy.ops.render.render(write_still=True)
                nrm_png_str = str(nrm_out)
            finally:
                scene.render.film_transparent = prev_trans
                if bg is not None:
                    bg.inputs["Color"].default_value = prev_bg_c
                    bg.inputs["Strength"].default_value = prev_bg_s
                for obj in active_meshes:
                    obj.data.materials.clear()
                    obj.data.materials.append(depth_mat)

        cameras_meta[vname] = {
            "view_name": vname,
            "resolution": int(resolution),
            "ortho_scale": round(float(ortho_scale), 7),
            "location": [round(float(c), 7) for c in pos],
            "view_dir_ws": [round(float(c), 7) for c in view_dir_ws],
            "matrix_world": [[round(float(v), 8) for v in row] for row in mw],
            "matrix_world_inv": [[round(float(v), 8) for v in row] for row in mwi],
            "depth_f32_path": str(f32_path),
            "silhouette_png_path": str(sil_path),
            "occluder_mask_png_path": occ_mask_path_str,
            "pos_png_path": pos_png_str,
            "normal_png_path": nrm_png_str,
            "origin": "bottom_left",
        }

    cam_json_path = out_dir / "cameras.json"
    payload = {
        "glb_path": str(Path(glb_path).resolve()),
        "resolution": int(resolution),
        "bbox_min": [round(float(mn.x), 6), round(float(mn.y), 6), round(float(mn.z), 6)],
        "bbox_max": [round(float(mx.x), 6), round(float(mx.y), 6), round(float(mx.z), 6)],
        "extent": round(float(extent), 6),
        "clip_plane": clip_plane,
        "object_filter": object_filter,
        "cameras": cameras_meta,
    }
    cam_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "cameras_json_path": str(cam_json_path),
        "depth_f32_paths": depth_f32_paths,
        "silhouette_png_paths": sil_png_paths,
        "bbox_min": payload["bbox_min"],
        "bbox_max": payload["bbox_max"],
        "extent": payload["extent"],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def export_textured_pbr_glb(
    uv_proxy_glb_path: str,
    output_glb_path: str,
    *,
    per_object_textures: dict[str, dict[str, str]],
    export_format: str = "GLB",
    articulation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export textured glTF 2.0 PBR asset with shared packed ORM (R=AO, G=Rough, B=Metal) & sockets."""
    t0 = time.perf_counter()
    _clear_scene_clean()
    src = Path(uv_proxy_glb_path).resolve()
    out = Path(output_glb_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.import_model(str(src), merge_vertices=False, import_shading="NORMALS")

    meshes = geometry_ops.get_mesh_objects()
    empties = [o for o in bpy.context.scene.objects if o.type == "EMPTY"]
    if not meshes:
        raise ValueError(f"No mesh objects in {src}")

    if articulation_overrides:
        for obj in meshes:
            for key, spec in articulation_overrides.items():
                if key.lower() in obj.name.lower():
                    if isinstance(spec, dict):
                        degs = spec.get("euler_deg", [0.0, 0.0, 0.0])
                        piv = Vector(spec.get("pivot", [0.0, 0.0, 0.0]))
                    else:
                        degs = spec
                        piv = obj.matrix_world.translation.copy()
                    rot_m = Euler((math.radians(degs[0]), math.radians(degs[1]), math.radians(degs[2])), "XYZ").to_matrix().to_4x4()
                    pivot_xf = Matrix.Translation(piv) @ rot_m @ Matrix.Translation(-piv)
                    obj.matrix_world = pivot_xf @ obj.matrix_world
        bpy.context.view_layer.update()

    assigned: dict[str, str] = {}
    for idx, obj in enumerate(meshes):
        geometry_ops.set_smooth_shading(obj)
        tex_spec: dict[str, str] | None = None
        for k, d in per_object_textures.items():
            if k == obj.name:
                tex_spec = d
                break
        if tex_spec is None:
            for k, d in per_object_textures.items():
                if k == "*" or k.lower() in obj.name.lower():
                    tex_spec = d
                    break
        if tex_spec is None:
            raise ValueError(f"No texture specification matched mesh '{obj.name}' (keys={list(per_object_textures)}).")
        mat_name = tex_spec.get("material_name") or f"Mat_PBR_{_sanitize_file_token(obj.name)}_{idx}"
        mat = _make_full_pbr_material(
            mat_name,
            base_color_path=tex_spec.get("base_color", ""),
            normal_path=tex_spec.get("normal_tangent", ""),
            orm_path=tex_spec.get("orm", ""),
            emission_path=tex_spec.get("emission", ""),
            preview_multiply_ao=False,
            ao_preview_strength=0.0,
            normal_strength=float(tex_spec.get("normal_strength", 1.0)),
            specular_ior_level=float(tex_spec.get("specular_ior_level", 0.5)),
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        assigned[obj.name] = mat_name

    geometry_ops.ensure_object_mode()
    geometry_ops.deselect_all()
    for obj in meshes:
        obj.hide_render = False
        obj.hide_viewport = False
        obj.select_set(True)
    for em in empties:
        em.select_set(True)

    fmt = "GLTF_SEPARATE" if export_format.upper() == "GLTF_SEPARATE" else "GLB"
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format=fmt,
        use_selection=True,
        export_apply=False,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_extras=True,
        export_image_format="AUTO",
    )
    return {
        "output_path": str(out),
        "export_format": fmt,
        "output_size_bytes": int(out.stat().st_size),
        "mesh_count": len(meshes),
        "socket_count": sum(1 for e in empties if e.name.startswith("Socket_")),
        "assigned_materials": assigned,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def render_texture_proof_views(
    glb_path: str,
    output_dir: str,
    *,
    mode: str = "clay",
    views: list[str] | None = None,
    resolution: int = 768,
    normal_map_path: str = "",
    ao_map_path: str = "",
    base_color_map_path: str = "",
    orm_map_path: str = "",
    emission_map_path: str = "",
    overlay_map_path: str = "",
    lighting_env: str = "neutral_studio",
    per_object_maps: dict[str, dict[str, str]] | None = None,
    closeup_regions: list[dict[str, Any]] | None = None,
    articulation_overrides: dict[str, list[float]] | None = None,
    fixed_bbox_min: list[float] | None = None,
    fixed_bbox_max: list[float] | None = None,
    file_prefix: str = "",
    transparent_bg: bool = False,
    bg_color: tuple[float, float, float] = (0.11, 0.12, 0.14),
    include_calibration_swatches: bool = False,
    normal_strength: float = 1.0,
    ao_preview_strength: float = 0.0,
    use_normal_map: bool = True,
    use_orm_map: bool = True,
    specular_ior_level: float = 0.5,
) -> dict[str, Any]:
    """Render high-contrast frozen-camera studio proof views & macro close-ups."""
    t0 = time.perf_counter()
    _clear_scene_clean()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    geometry_ops.import_model(str(Path(glb_path).resolve()), merge_vertices=(mode == "clay" or mode == "wireframe"), import_shading="NORMALS")

    meshes = geometry_ops.get_mesh_objects()
    if not meshes:
        raise ValueError(f"No mesh objects in {glb_path}")
    for o in meshes:
        geometry_ops.set_smooth_shading(o)

    # Apply optional rigid articulation overrides (supports optional world hinge pivot!)
    if articulation_overrides:
        for obj in meshes:
            for key, spec in articulation_overrides.items():
                if key.lower() in obj.name.lower():
                    if isinstance(spec, dict):
                        degs = spec.get("euler_deg", [0.0, 0.0, 0.0])
                        piv = Vector(spec.get("pivot", [0.0, 0.0, 0.0]))
                    else:
                        degs = spec
                        piv = obj.matrix_world.translation.copy()
                    rot_m = Euler((math.radians(degs[0]), math.radians(degs[1]), math.radians(degs[2])), "XYZ").to_matrix().to_4x4()
                    pivot_xf = Matrix.Translation(piv) @ rot_m @ Matrix.Translation(-piv)
                    obj.matrix_world = pivot_xf @ obj.matrix_world
        bpy.context.view_layer.update()

    def _lookup_obj_maps(obj_name: str) -> dict[str, str]:
        if per_object_maps:
            for k, mdict in per_object_maps.items():
                if k == obj_name:
                    return mdict
            for k, mdict in per_object_maps.items():
                if k == "*" or k.lower() in obj_name.lower():
                    return mdict
        return {}

    # Assign material according to proof mode
    if mode == "uv_checker":
        mat = _make_uv_checker_material()
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode == "surface_distance":
        for idx, o in enumerate(meshes):
            ca_name = o.data.color_attributes[0].name if (o.data.color_attributes and len(o.data.color_attributes) > 0) else "DistHeat"
            mat = _make_vertex_color_heat_material(f"_ForgeProof_DistHeat_{idx}", attr_name=ca_name)
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode == "wireframe":
        mat = inspection_render._make_wireframe_material()
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode in ("normal_only", "normal_ao"):
        use_ao = (mode == "normal_ao")
        for idx, o in enumerate(meshes):
            md = _lookup_obj_maps(o.name)
            np_path = md.get("normal_tangent", normal_map_path)
            ap_path = md.get("ao", ao_map_path)
            mat = _make_normal_ao_proof_material(f"_ProofNrm_{idx}", np_path, ap_path, use_ao=use_ao)
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode == "base_color_only":
        for idx, o in enumerate(meshes):
            md = _lookup_obj_maps(o.name)
            bc_path = md.get("base_color", base_color_map_path)
            mat = _make_unlit_image_material(f"_ProofBaseColor_{idx}", bc_path, colorspace="sRGB")
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode == "texture_overlay":
        for idx, o in enumerate(meshes):
            md = _lookup_obj_maps(o.name)
            ov_path = md.get("overlay", overlay_map_path)
            mat = _make_unlit_image_material(f"_ProofOverlay_{idx}", ov_path, colorspace="sRGB")
            o.data.materials.clear()
            o.data.materials.append(mat)
    elif mode == "pbr_shaded":
        # Match glTF/Godot PBR shader behavior: respect explicit ao_preview_strength & ablation flags.
        # In neutral_calibrated mode, default ao_preview_strength=0.0 avoids double-darkening base color;
        # callers pass ao_preview_strength>0.0 explicitly for controlled lighting/AO ablations.
        use_ao_mult = (lighting_env != "neutral_calibrated") and (ao_preview_strength <= 0.0) and use_orm_map
        for idx, o in enumerate(meshes):
            md = _lookup_obj_maps(o.name)
            mat = _make_full_pbr_material(
                f"_ProofPBR_{idx}",
                base_color_path=md.get("base_color", base_color_map_path),
                normal_path=md.get("normal_tangent", normal_map_path),
                orm_path=md.get("orm", orm_map_path),
                emission_path=md.get("emission", emission_map_path),
                preview_multiply_ao=use_ao_mult,
                ao_preview_strength=float(ao_preview_strength),
                normal_strength=float(md.get("normal_strength", normal_strength)),
                use_normal_map=bool(use_normal_map),
                use_orm_map=bool(use_orm_map),
                specular_ior_level=float(md.get("specular_ior_level", specular_ior_level)),
            )
            o.data.materials.clear()
            o.data.materials.append(mat)
    else:
        mat = inspection_render._make_clay_material()
        for o in meshes:
            o.data.materials.clear()
            o.data.materials.append(mat)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = bool(transparent_bg)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent_bg else "RGB"
    if mode in ("base_color_only", "texture_overlay"):
        scene.view_settings.view_transform = "Standard"
    else:
        scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = scene.world or bpy.data.worlds.new("_FP_World")
    scene.world = world
    wnt = getattr(world, "node_tree", None)
    if wnt is None:
        world.use_nodes = True
        wnt = world.node_tree
    bg = next((n for n in wnt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        if lighting_env == "neutral_calibrated":
            # Two-branch world shader matched to Godot 4.7.2 neutral sky-IBL studio:
            # - Camera rays see flat neutral #3A3E46 backdrop (linear ~0.044, 0.049, 0.060)
            # - Diffuse/glossy rays see a soft neutral sky dome for metallic reflections & ambient fill!
            wnt.nodes.clear()
            wout = wnt.nodes.new("ShaderNodeOutputWorld")
            mix_sh = wnt.nodes.new("ShaderNodeMixShader")
            lp = wnt.nodes.new("ShaderNodeLightPath")
            bg_cam = wnt.nodes.new("ShaderNodeBackground")
            bg_cam.inputs["Color"].default_value = (0.042, 0.048, 0.061, 1.0)
            bg_cam.inputs["Strength"].default_value = 1.0
            bg_env = wnt.nodes.new("ShaderNodeBackground")
            bg_env.inputs["Strength"].default_value = 0.85
            tc = wnt.nodes.new("ShaderNodeTexCoord")
            sep = wnt.nodes.new("ShaderNodeSeparateXYZ")
            ramp = wnt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.0
            ramp.color_ramp.elements[0].color = (0.14, 0.15, 0.18, 1.0)
            ramp.color_ramp.elements[1].position = 0.50
            ramp.color_ramp.elements[1].color = (0.52, 0.55, 0.60, 1.0)
            top_el = ramp.color_ramp.elements.new(1.0)
            top_el.color = (0.36, 0.39, 0.44, 1.0)
            wnt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
            wnt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
            wnt.links.new(ramp.outputs["Color"], bg_env.inputs["Color"])
            wnt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
            wnt.links.new(bg_env.outputs["Background"], mix_sh.inputs[1])
            wnt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
            wnt.links.new(mix_sh.outputs["Shader"], wout.inputs["Surface"])
        elif lighting_env == "warm_outdoor" and mode == "pbr_shaded":
            bg.inputs["Color"].default_value = (0.36, 0.44, 0.56, 1.0)
            bg.inputs["Strength"].default_value = 0.42
        elif lighting_env == "dramatic_rim" and mode == "pbr_shaded":
            bg.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1.0)
            bg.inputs["Strength"].default_value = 0.25
        else:
            bg.inputs["Color"].default_value = (*bg_color, 1.0)
            bg.inputs["Strength"].default_value = 0.35

    if fixed_bbox_min and fixed_bbox_max:
        bmin = Vector(fixed_bbox_min)
        bmax = Vector(fixed_bbox_max)
    else:
        bmin, bmax, _ = _world_bbox_of_objects(meshes)
    center = (bmin + bmax) * 0.5
    extent = max(bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z, 0.2)
    dist = extent * 2.2

    _setup_studio_lights(scene, center, dist, lighting_env=lighting_env)
    if include_calibration_swatches:
        _spawn_calibration_swatches(scene, center, extent)

    cam_data = bpy.data.cameras.new("_FP_Cam")
    cam_data.type = "ORTHO"
    cam_data.clip_start = 0.001
    cam_data.clip_end = dist * 20.0
    cam_obj = bpy.data.objects.new("_FP_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    prefix = f"{file_prefix}_" if file_prefix else ""
    rendered: dict[str, str] = {}

    # 1. Full-asset canonical views
    for vname in (views or ["front", "back", "left", "right", "front_left_3q"]):
        pos, euler = inspection_render._view_pose(vname, center, dist)
        cam_obj.location = pos
        if euler is not None:
            cam_obj.rotation_euler = euler
        else:
            cam_obj.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
        cam_data.ortho_scale = extent * (2.15 if vname == "gameplay_distance" else 1.18)
        out_png = out_dir / f"{prefix}{mode}_{vname}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered[vname] = str(out_png)

    # 2. Macro close-up regions
    for reg in (closeup_regions or []):
        rname = _sanitize_file_token(str(reg.get("name", "closeup")))
        rbmin = Vector(reg["bbox_min"])
        rbmax = Vector(reg["bbox_max"])
        rc = (rbmin + rbmax) * 0.5
        rext = max(rbmax.x - rbmin.x, rbmax.y - rbmin.y, rbmax.z - rbmin.z, 0.05)
        rdist = max(dist, rext * 4.5)
        cam_data.ortho_scale = rext * float(reg.get("margin", 1.25))
        for vname in (reg.get("views") or ["front", "front_left_3q"]):
            pos, euler = inspection_render._view_pose(vname, rc, rdist)
            cam_obj.location = pos
            if euler is not None:
                cam_obj.rotation_euler = euler
            else:
                cam_obj.rotation_euler = (rc - pos).to_track_quat("-Z", "Y").to_euler()
            out_png = out_dir / f"{prefix}{mode}_cu_{rname}_{vname}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            rendered[f"cu_{rname}_{vname}"] = str(out_png)

    return {
        "mode": mode,
        "resolution": int(resolution),
        "renders": rendered,
        "bbox_min": [round(bmin.x, 5), round(bmin.y, 5), round(bmin.z, 5)],
        "bbox_max": [round(bmax.x, 5), round(bmax.y, 5), round(bmax.z, 5)],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
