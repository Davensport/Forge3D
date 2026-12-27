"""Reusable Blender 5.2 organic seam transition repair & regional topology optimization (R3-D).

Strictly Python stdlib + bpy / bmesh / mathutils + sibling forge3d_bridge modules.
Preserves protected armor/accessories untouched while smoothing concave merge indentations
(e.g. neck-to-torso transitions) and building balanced proxies with clean quad conversion.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

from . import anatomy_ops, geometry_ops, repair_ops


def repair_organic_seam_transition(
    input_glb_path: str,
    output_glb_path: str,
    *,
    plane_origin_bl: list[float],
    plane_normal_bl: list[float],
    collar_half_width_m: float = 0.085,
    max_lateral_radius_m: float = 0.28,
    smooth_iterations: int = 8,
    inflate_factor: float = 0.35,
    protected_aabbs_bl: list[Any] | None = None,
    export_normals: bool = False,
) -> dict[str, Any]:
    """Repair concave neck-to-torso / limb merge indentations while locking protected armor/parts.

    Uses bounded collar-band Taubin smoothing + subtle outward radial volume inflation strictly
    along the concave seam ring so armor plates, horns, and facial features remain untouched.
    """
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    src = Path(input_glb_path).resolve()
    dst = Path(output_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input mesh not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    geometry_ops.import_model(str(src), merge_vertices=True, import_shading="NORMALS")
    objs = geometry_ops.get_mesh_objects()
    if not objs:
        raise ValueError("No mesh objects loaded for seam repair.")
    obj = objs[0]
    if len(objs) > 1:
        geometry_ops.deselect_all()
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.join()

    geometry_ops.deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    origin = Vector(tuple(float(x) for x in plane_origin_bl))
    normal = Vector(tuple(float(x) for x in plane_normal_bl)).normalized()
    prot_boxes = anatomy_ops._parse_boxes(protected_aabbs_bl)

    bm = bmesh.new()
    collar_verts: list[tuple[bmesh.types.BMVert, float]] = []
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.normal_update()

        for v in bm.verts:
            if anatomy_ops._point_in_any_box(v.co, prot_boxes, eps=0.0):
                continue
            rel = v.co - origin
            sd = rel.dot(normal)
            if abs(sd) > float(collar_half_width_m):
                continue
            perp = rel - normal * sd
            if perp.length > float(max_lateral_radius_m):
                continue
            # Cosine bell falloff peaking exactly on the merge plane (sd=0)
            w = 0.5 * (1.0 + math.cos(math.pi * min(1.0, abs(sd) / max(1e-5, float(collar_half_width_m)))))
            collar_verts.append((v, w))

        # Volume-preserving Taubin smoothing (alternating shrink/inflate) + gentle outward groove lift
        if collar_verts:
            for it in range(max(1, int(smooth_iterations))):
                lam = 0.42 if (it % 2 == 0) else -0.40
                updates: list[tuple[bmesh.types.BMVert, Vector]] = []
                for v, w in collar_verts:
                    nbs = [e.other_vert(v).co for e in v.link_edges]
                    if len(nbs) < 3:
                        continue
                    avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / float(len(nbs))
                    delta = (avg - v.co) * (lam * w)
                    # Subtle outward inflation on concave trough vertices only (avg sits outward along normal)
                    if it == 0 and inflate_factor > 0.0:
                        to_avg = avg - v.co
                        if to_avg.dot(v.normal) > 0.0:
                            delta += v.normal * min(0.012, to_avg.length * float(inflate_factor) * w)
                    updates.append((v, v.co + delta))
                for v, nco in updates:
                    v.co = nco

        repair_ops._collapse_degenerates_manifold_safe(bm, area_eps=1e-12, edge_eps=1e-6, max_passes=3)
        stats = anatomy_ops._count_bm_topology(bm)
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()

    geometry_ops.deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(dst),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_normals=bool(export_normals),
        export_texcoords=False,
        export_materials="NONE",
    )

    return {
        "input_glb_path": str(src),
        "output_glb_path": str(dst),
        "collar_verts_adjusted": len(collar_verts),
        "post_topology": stats,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def optimize_regional_topology(
    input_glb_path: str,
    output_glb_path: str,
    *,
    target_triangles: int = 90000,
    protection_zones: list[dict[str, Any]] | None = None,
    convert_flat_tris_to_quads: bool = True,
    reproject_surface: bool = True,
    export_normals: bool = True,
) -> dict[str, Any]:
    """Optimize a high-resolution working master into a balanced regional-budget mesh.

    Note: This produces a high-quality, deformation-zone-weighted optimized mesh with optional
    flat-angle quad conversion and surface reprojection — NOT hand-authored hero edge-flow
    animation retopology.
    """
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    src = Path(input_glb_path).resolve()
    dst = Path(output_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input mesh not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    geometry_ops.import_model(str(src), merge_vertices=True, import_shading="NORMALS")
    objs = geometry_ops.get_mesh_objects()
    if not objs:
        raise ValueError("No mesh objects loaded for topology optimization.")
    obj = objs[0]
    if len(objs) > 1:
        geometry_ops.deselect_all()
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.join()

    geometry_ops.deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    before_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)

    # Keep duplicate untouched high-res reference for bounded surface reprojection
    hi_ref = None
    if reproject_surface:
        hi_ref = obj.copy()
        hi_ref.data = obj.data.copy()
        bpy.context.scene.collection.objects.link(hi_ref)

    # Paint vertex importance group weighting deformation joints & focal features
    vg = obj.vertex_groups.new(name="Forge3D_RegionWeight")
    zone_defs = protection_zones or []
    weights = [0.22] * len(obj.data.vertices)
    for z in zone_defs:
        mn = z.get("bounds_min") or z.get("min_bl")
        mx = z.get("bounds_max") or z.get("max_bl")
        wt = max(0.05, min(1.0, float(z.get("weight", 0.35))))
        if not mn or not mx:
            continue
        x0, y0, z0 = float(mn[0]), float(mn[1]), float(mn[2])
        x1, y1, z1 = float(mx[0]), float(mx[1]), float(mx[2])
        for v in obj.data.vertices:
            c = v.co
            if x0 <= c.x <= x1 and y0 <= c.y <= y1 and z0 <= c.z <= z1:
                if wt > weights[v.index]:
                    weights[v.index] = wt
    for vi, w in enumerate(weights):
        vg.add([vi], w, "REPLACE")

    if before_tris > int(target_triangles):
        dec = obj.modifiers.new(name="RegionDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.02, min(1.0, float(target_triangles) / float(before_tris)))
        dec.vertex_group = vg.name
        dec.vertex_group_factor = 0.62
        dec.invert_vertex_group = True
        dec.use_collapse_triangulate = True
        geometry_ops.deselect_all()
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=dec.name)

    quad_faces_after = 0
    if convert_flat_tris_to_quads:
        try:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.tris_convert_to_quads(
                face_threshold=math.radians(38.0),
                shape_threshold=math.radians(38.0),
                uvs=False,
                materials=True,
            )
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            if bpy.context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")

    if hi_ref is not None:
        try:
            sw = obj.modifiers.new(name="Reproject", type="SHRINKWRAP")
            sw.wrap_method = "NEAREST_SURFACEPOINT"
            sw.target = hi_ref
            sw.offset = 0.0
            geometry_ops.deselect_all()
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=sw.name)
        finally:
            bpy.data.objects.remove(hi_ref, do_unlink=True)

    # Final manifold/degenerate check
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        repair_ops._collapse_degenerates_manifold_safe(bm, area_eps=1e-12, edge_eps=1e-6, max_passes=3)
        quad_faces_after = sum(1 for f in bm.faces if len(f.verts) == 4)
        after_stats = anatomy_ops._count_bm_topology(bm)
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()

    geometry_ops.set_smooth_shading(obj)
    after_tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)

    geometry_ops.deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(dst),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_normals=bool(export_normals),
        export_texcoords=False,
        export_materials="NONE",
    )

    return {
        "input_glb_path": str(src),
        "output_glb_path": str(dst),
        "before_triangles": before_tris,
        "after_triangles": after_tris,
        "after_polygons": len(obj.data.polygons),
        "quad_faces": quad_faces_after,
        "quad_pct": round(100.0 * quad_faces_after / max(1, len(obj.data.polygons)), 1),
        "post_topology": after_stats,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
