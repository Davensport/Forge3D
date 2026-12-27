"""Reusable Blender 5.2 functional facial anatomy, safe repair & movement operations (R3-B).

Strictly Python stdlib + bpy / bmesh / mathutils + sibling forge3d_bridge modules.
Zero Drake-specific coordinates, colors, filenames, or asset assumptions live in this module:
every anatomical parameter is supplied explicitly through `plan_dict` (`FacialAnatomyPlan`).
"""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import geometry_ops, repair_ops


def _ensure_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    return nt


def _make_pbr_solid_material(
    name: str,
    rgb_u8: list[int],
    *,
    roughness: float = 0.55,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    specular_ior: float = 0.5,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lin = tuple(_srgb_to_linear(max(0.0, min(1.0, float(c) / 255.0))) for c in rgb_u8[:3])
    bsdf.inputs["Base Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _make_textured_pbr_material(
    name: str,
    base_color_path: str,
    *,
    orm_path: str = "",
    normal_path: str = "",
    normal_strength: float = 1.0,
    roughness_fallback: float = 0.5,
    coat_weight: float = 0.0,
    specular_ior: float = 0.5,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if base_color_path and Path(base_color_path).exists():
        img = bpy.data.images.load(str(Path(base_color_path).resolve()), check_existing=True)
        img.colorspace_settings.name = "sRGB"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if orm_path and Path(orm_path).exists():
        img_o = bpy.data.images.load(str(Path(orm_path).resolve()), check_existing=True)
        img_o.colorspace_settings.name = "Non-Color"
        tex_o = nt.nodes.new("ShaderNodeTexImage")
        tex_o.image = img_o
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_o.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        # Wire glTF Material Output Occlusion for Blender 5.2 glTF 2.0 shared ORM export
        try:
            ng_name = "glTF Material Output"
            ng = bpy.data.node_groups.get(ng_name)
            if ng is None:
                ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
                ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
            gn = nt.nodes.new("ShaderNodeGroup")
            gn.node_tree = ng
            if "Occlusion" in gn.inputs:
                nt.links.new(sep.outputs["Red"], gn.inputs["Occlusion"])
        except Exception:
            pass
    else:
        bsdf.inputs["Roughness"].default_value = float(roughness_fallback)

    if normal_path and Path(normal_path).exists():
        img_n = bpy.data.images.load(str(Path(normal_path).resolve()), check_existing=True)
        img_n.colorspace_settings.name = "Non-Color"
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = img_n
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = float(normal_strength)
        nt.links.new(tex_n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _point_in_any_box(pt: Vector, boxes: list[tuple[Vector, Vector]], eps: float = 0.002) -> bool:
    for bmin, bmax in boxes:
        if (
            bmin.x - eps <= pt.x <= bmax.x + eps
            and bmin.y - eps <= pt.y <= bmax.y + eps
            and bmin.z - eps <= pt.z <= bmax.z + eps
        ):
            return True
    return False


def _parse_boxes(raw_boxes: list[Any] | None) -> list[tuple[Vector, Vector]]:
    out: list[tuple[Vector, Vector]] = []
    for entry in raw_boxes or []:
        if isinstance(entry, dict):
            mn = entry.get("min_bl") or entry.get("min")
            mx = entry.get("max_bl") or entry.get("max")
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            mn, mx = entry[0], entry[1]
        else:
            continue
        if mn is None or mx is None or len(mn) != 3 or len(mx) != 3:
            continue
        v0 = Vector((float(mn[0]), float(mn[1]), float(mn[2])))
        v1 = Vector((float(mx[0]), float(mx[1]), float(mx[2])))
        out.append((
            Vector((min(v0.x, v1.x), min(v0.y, v1.y), min(v0.z, v1.z))),
            Vector((max(v0.x, v1.x), max(v0.y, v1.y), max(v0.z, v1.z))),
        ))
    return out


def _enumerate_boundary_loops(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMEdge]]:
    bd_edges = [e for e in bm.edges if e.is_valid and len(e.link_faces) == 1]
    if not bd_edges:
        return []
    vert_to_edges: dict[int, list[bmesh.types.BMEdge]] = {}
    for e in bd_edges:
        vert_to_edges.setdefault(e.verts[0].index, []).append(e)
        vert_to_edges.setdefault(e.verts[1].index, []).append(e)
    visited: set[int] = set()
    loops: list[list[bmesh.types.BMEdge]] = []
    for start in bd_edges:
        if start.index in visited:
            continue
        comp: list[bmesh.types.BMEdge] = []
        q = deque([start])
        visited.add(start.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for v in cur.verts:
                for nb in vert_to_edges.get(v.index, ()):
                    if nb.index not in visited:
                        visited.add(nb.index)
                        q.append(nb)
        loops.append(comp)
    return loops


def _loop_stats(edges: list[bmesh.types.BMEdge], mw: Matrix) -> tuple[list[bmesh.types.BMVert], Vector, float, float]:
    vmap: dict[int, bmesh.types.BMVert] = {}
    for e in edges:
        for v in e.verts:
            vmap[v.index] = v
    verts = list(vmap.values())
    pts = [mw @ v.co for v in verts]
    ctr = sum(pts, Vector((0.0, 0.0, 0.0))) / max(1, len(pts))
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    span = (mx - mn).length
    # Simple best-fit plane RMS via covariance power iteration (pure stdlib/mathutils)
    if len(pts) >= 3:
        cxx = cyy = czz = cxy = cxz = cyz = 0.0
        for p in pts:
            d = p - ctr
            cxx += d.x * d.x
            cyy += d.y * d.y
            czz += d.z * d.z
            cxy += d.x * d.y
            cxz += d.x * d.z
            cyz += d.y * d.z
        cov = Matrix(((cxx, cxy, cxz), (cxy, cyy, cyz), (cxz, cyz, czz)))
        try:
            # Smallest eigenvalue direction via checking cross products of dominant spread vectors
            best_n = Vector((0.0, 0.0, 1.0))
            best_rms = float("inf")
            for k in range(3):
                cand = Vector((1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0, 1.0 if k == 2 else 0.0))
                rms = math.sqrt(sum((cand.dot(p - ctr)) ** 2 for p in pts) / len(pts))
                if rms < best_rms:
                    best_rms = rms
                    best_n = cand
            # One SVD-free refinement using cross of two farthest-apart loop vectors
            p0 = max(pts, key=lambda p: (p - ctr).length_squared)
            v0 = p0 - ctr
            if v0.length > 1e-8:
                v0.normalize()
                p1 = max(pts, key=lambda p: (p - ctr - v0 * v0.dot(p - ctr)).length_squared)
                v1 = p1 - ctr - v0 * v0.dot(p1 - ctr)
                if v1.length > 1e-8:
                    v1.normalize()
                    n_fit = v0.cross(v1).normalized()
                    rms_fit = math.sqrt(sum((n_fit.dot(p - ctr)) ** 2 for p in pts) / len(pts))
                    if rms_fit < best_rms:
                        best_rms = rms_fit
                        _ = best_n, cov
            planarity_rms = best_rms
        except Exception:
            planarity_rms = 0.0
    else:
        planarity_rms = 0.0
    return verts, ctr, span, planarity_rms


def _cap_loop_fan_manifold(bm: bmesh.types.BMesh, edges: list[bmesh.types.BMEdge]) -> int:
    """Cap a single boundary loop with a clean centroid triangle fan oriented consistently."""
    created = 0
    # Compute centroid
    vmap: dict[int, bmesh.types.BMVert] = {}
    for e in edges:
        for v in e.verts:
            vmap[v.index] = v
    if len(vmap) < 3:
        return 0
    ctr_co = sum((v.co for v in vmap.values()), Vector((0.0, 0.0, 0.0))) / len(vmap)
    v_ctr = bm.verts.new(ctr_co)

    for e in edges:
        if not e.is_valid or len(e.link_faces) != 1:
            continue
        f_adj = e.link_faces[0]
        # Find adjacent face's directed traversal of edge e; reverse it for consistent winding!
        a, b = e.verts[0], e.verts[1]
        for lp in f_adj.loops:
            if lp.edge == e:
                a = lp.link_loop_next.vert
                b = lp.vert
                break
        try:
            bm.faces.new((a, b, v_ctr))
            created += 1
        except ValueError:
            pass
    return created


def _count_bm_topology(bm: bmesh.types.BMesh) -> dict[str, int]:
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bd = sum(1 for e in bm.edges if e.is_valid and len(e.link_faces) == 1)
    nm = sum(1 for e in bm.edges if e.is_valid and len(e.link_faces) > 2)
    deg = sum(1 for f in bm.faces if f.is_valid and f.calc_area() < 1e-12)
    loops = len(_enumerate_boundary_loops(bm))
    return {"verts": len(bm.verts), "faces": len(bm.faces), "bd": bd, "nm": nm, "deg": deg, "loops": loops}


def repair_small_unintended_boundaries(
    input_glb_path: str,
    output_glb_path: str,
    *,
    intentional_opening_boxes_bl: list[Any] | None = None,
    protected_aabbs_bl: list[Any] | None = None,
    max_hole_span_ratio: float = 0.045,
    max_loop_verts: int = 260,
    remove_micro_specks: bool = True,
    micro_speck_face_ratio: float = 0.0005,
    export_normals: bool = False,
) -> dict[str, Any]:
    """Conservatively repair small unintended boundary defects while preserving intentional openings."""
    geometry_ops.reset_scene()
    src = Path(input_glb_path).resolve()
    dst = Path(output_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input mesh not found: {src}")
    if src == dst:
        raise ValueError("output_glb_path must differ from input_glb_path.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    geometry_ops.import_model(str(src), merge_vertices=True, import_shading="NORMALS")
    objs = geometry_ops.get_mesh_objects()
    if not objs:
        raise ValueError("No mesh objects loaded for repair.")
    obj = objs[0]
    if len(objs) > 1:
        geometry_ops.deselect_all()
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.join()

    # Apply transforms cleanly so world coordinates match mesh vertices
    geometry_ops.deselect_all()
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    int_boxes = _parse_boxes(intentional_opening_boxes_bl)
    prot_boxes = _parse_boxes(protected_aabbs_bl)
    bmin, bmax = repair_ops._world_aabb(obj)
    diag = max(1e-6, (bmax - bmin).length)
    max_span = diag * float(max_hole_span_ratio)

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        before = _count_bm_topology(bm)

        # Weld strictly coincident vertices inside the object (tolerance 1e-6)
        if before["bd"] > 0:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()

        loops_raw = _enumerate_boundary_loops(bm)
        loop_audits: list[dict[str, Any]] = []
        repaired_loops = 0
        skipped_int = 0
        skipped_prot = 0
        mw = obj.matrix_world

        for li, edges in enumerate(loops_raw):
            verts, ctr, span, plan_rms = _loop_stats(edges, mw)
            span_ratio = span / diag
            audit = {
                "loop_index": li,
                "vertex_count": len(verts),
                "edge_count": len(edges),
                "center_bl": [round(float(ctr.x), 5), round(float(ctr.y), 5), round(float(ctr.z), 5)],
                "span_m": round(float(span), 5),
                "span_ratio_diag": round(float(span_ratio), 5),
                "planarity_rms": round(float(plan_rms), 6),
                "classification": "accidental_defect",
                "repaired": False,
                "reason": "",
            }
            if _point_in_any_box(ctr, int_boxes):
                audit["classification"] = "intentional_opening"
                audit["reason"] = "Centroid lies inside declared intentional opening box."
                skipped_int += 1
            elif _point_in_any_box(ctr, prot_boxes):
                audit["classification"] = "protected_skip"
                audit["reason"] = "Centroid lies inside protected region AABB."
                skipped_prot += 1
            elif span > max_span or len(verts) > int(max_loop_verts):
                audit["classification"] = "intentional_opening"
                audit["reason"] = f"Exceeds small-hole threshold (span={span:.4f}>{max_span:.4f} or verts={len(verts)}>{max_loop_verts})."
                skipped_int += 1
            else:
                created = _cap_loop_fan_manifold(bm, edges)
                if created > 0:
                    audit["repaired"] = True
                    audit["reason"] = f"Capped accidental small defect with {created} manifold fan triangles."
                    repaired_loops += 1
                else:
                    audit["reason"] = "Cap creation produced 0 triangles."
            loop_audits.append(audit)

        # Degenerate cleanup (manifold-safe)
        deg_before = sum(1 for f in bm.faces if f.is_valid and f.calc_area() < 1e-12)
        repair_ops._collapse_degenerates_manifold_safe(bm, area_eps=1e-12, edge_eps=1e-6, max_passes=4)
        deg_after = sum(1 for f in bm.faces if f.is_valid and f.calc_area() < 1e-12)

        # Optional micro-speck removal (strictly tiny isolated islands)
        specks_removed = 0
        if remove_micro_specks and len(bm.faces) > 200:
            bm.faces.index_update()
            seen: set[int] = set()
            islands: list[list[bmesh.types.BMFace]] = []
            for f in bm.faces:
                if f.index in seen:
                    continue
                q = deque([f])
                seen.add(f.index)
                isl: list[bmesh.types.BMFace] = []
                while q:
                    cf = q.popleft()
                    isl.append(cf)
                    for e in cf.edges:
                        for nf in e.link_faces:
                            if nf.index not in seen:
                                seen.add(nf.index)
                                q.append(nf)
                islands.append(isl)
            if len(islands) > 1:
                min_keep = max(32, int(len(bm.faces) * float(micro_speck_face_ratio)))
                largest = max(len(i) for i in islands)
                del_faces = []
                for isl in islands:
                    if len(isl) < min_keep and len(isl) < largest:
                        del_faces.extend(isl)
                        specks_removed += 1
                if del_faces:
                    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

        after = _count_bm_topology(bm)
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

    repair_safe_ok = (after["nm"] <= before["nm"]) and (after["loops"] <= skipped_int + skipped_prot)
    fallback_recommended = after["nm"] > before["nm"] or (after["bd"] > before["bd"])
    return {
        "input_glb_path": str(src),
        "output_glb_path": str(dst),
        "bbox_diagonal": round(diag, 5),
        "before_vertices": before["verts"],
        "before_faces": before["faces"],
        "before_boundary_edges": before["bd"],
        "before_boundary_loops": before["loops"],
        "before_non_manifold_edges": before["nm"],
        "before_degenerate_triangles": before["deg"],
        "before_watertight": (before["bd"] == 0 and before["nm"] == 0),
        "after_vertices": after["verts"],
        "after_faces": after["faces"],
        "after_boundary_edges": after["bd"],
        "after_boundary_loops": after["loops"],
        "after_non_manifold_edges": after["nm"],
        "after_degenerate_triangles": after["deg"],
        "after_watertight": (after["bd"] == 0 and after["nm"] == 0),
        "repaired_loop_count": repaired_loops,
        "skipped_intentional_count": skipped_int,
        "skipped_protected_count": skipped_prot,
        "degenerates_collapsed": max(0, deg_before - deg_after),
        "micro_specks_removed": specks_removed,
        "loops": loop_audits,
        "repair_safe_ok": repair_safe_ok,
        "fallback_recommended": fallback_recommended,
        "notes": (
            f"Capped {repaired_loops} accidental small defect loop(s); "
            f"preserved {skipped_int} intentional and {skipped_prot} protected loop(s). "
            f"Boundary edges: {before['bd']} -> {after['bd']}, NM: {before['nm']} -> {after['nm']}, deg: {before['deg']} -> {after['deg']}."
        ),
    }


# ---------------------------------------------------------------------------
# Reusable Anatomical Geometry Builders
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _eval_seam_z(points_yz: list[list[float]], y: float) -> float:
    if not points_yz:
        return 0.0
    pts = sorted(points_yz, key=lambda p: p[0])
    if y <= pts[0][0]:
        return float(pts[0][1])
    if y >= pts[-1][0]:
        return float(pts[-1][1])
    for i in range(len(pts) - 1):
        y0, z0 = float(pts[i][0]), float(pts[i][1])
        y1, z1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        if y0 <= y <= y1:
            t = (y - y0) / max(1e-8, y1 - y0)
            return z0 + t * (z1 - z0)
    return float(pts[-1][1])


def _eval_width_profile(width_profile: list[list[float]], y: float, fallback_half_x: float) -> float:
    if not width_profile:
        return float(fallback_half_x)
    pts = sorted(width_profile, key=lambda p: p[0])
    if y <= pts[0][0]:
        return float(pts[0][1])
    if y >= pts[-1][0]:
        return float(pts[-1][1])
    for i in range(len(pts) - 1):
        y0, w0 = float(pts[i][0]), float(pts[i][1])
        y1, w1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        if y0 <= y <= y1:
            t = (y - y0) / max(1e-8, y1 - y0)
            return w0 + t * (w1 - w0)
    return float(pts[-1][1])


def _eye_local_basis(yaw_outward_deg: float, pitch_deg: float, side_sign: float) -> tuple[Vector, Vector, Vector]:
    """Return orthonormal (right, forward, up) basis for an eye/eyelid in Blender Z-up.

    `side_sign = +1.0` for anatomical left (+X); `-1.0` for anatomical right (-X).
    Front is canonical `-Y`. Positive `yaw_outward_deg` rotates forward outward away from midline.
    Positive `pitch_deg` pitches forward upward (+Z).
    """
    yaw = math.radians(float(yaw_outward_deg) * float(side_sign))
    pitch = math.radians(float(pitch_deg))
    fwd_h = Vector((math.sin(yaw), -math.cos(yaw), 0.0)).normalized()
    up_w = Vector((0.0, 0.0, 1.0))
    right = fwd_h.cross(up_w).normalized()
    fwd = (fwd_h * math.cos(pitch) + up_w * math.sin(pitch)).normalized()
    up = right.cross(fwd).normalized()
    return right, fwd, up


def _recess_orbital_socket_on_obj(
    obj: bpy.types.Object,
    eye_spec: dict[str, Any],
    protected_boxes: list[tuple[Vector, Vector]],
    socket_mat_idx: int,
) -> dict[str, Any]:
    """Locally subdivide & recess smooth almond-shaped orbital pockets without damaging brow/horns."""
    r_eye = float(eye_spec["eyeball_radius"])
    r_clear = r_eye * float(eye_spec.get("socket_clearance_ratio", 1.18))
    recess_max = r_eye * float(eye_spec.get("socket_recess_depth_ratio", 0.95))
    rim_ratio = float(eye_spec.get("socket_rim_radius_ratio", 1.32))
    yaw_orb = float(eye_spec.get("orbital_yaw_outward_deg", 28.0))
    pitch_orb = float(eye_spec.get("gaze_pitch_deg", 0.0))
    rx = r_eye * rim_ratio * 1.12
    rz = r_eye * rim_ratio * 0.88

    bm = bmesh.new()
    verts_moved = 0
    socket_faces = 0
    try:
        bm.from_mesh(obj.data)
        for side_key, sign in (("left_center_bl", 1.0), ("right_center_bl", -1.0)):
            ctr = Vector(tuple(float(x) for x in eye_spec[side_key]))
            right, fwd, up = _eye_local_basis(yaw_orb, pitch_orb, sign)

            # 1 pass of localized subdivision inside the orbital opening for clean rim smoothness
            bm.edges.ensure_lookup_table()
            sub_edges = []
            max_edge = r_eye * 0.17
            for e in bm.edges:
                mid = 0.5 * (e.verts[0].co + e.verts[1].co)
                d = mid - ctr
                lx = abs(d.dot(right))
                lz = abs(d.dot(up))
                ly = d.dot(fwd)
                if ly > -r_eye * 0.9 and ((lx / (rx * 1.15)) ** 2 + (lz / (rz * 1.15)) ** 2) <= 1.0:
                    if e.calc_length() > max_edge and not _point_in_any_box(mid, protected_boxes, eps=0.0):
                        sub_edges.append(e)
            if sub_edges:
                bmesh.ops.subdivide_edges(bm, edges=sub_edges, cuts=1, use_grid_fill=True)

            bm.verts.ensure_lookup_table()
            moved_verts: list[bmesh.types.BMVert] = []
            for v in bm.verts:
                if _point_in_any_box(v.co, protected_boxes, eps=0.0):
                    continue
                d = v.co - ctr
                lx = d.dot(right)
                ly = d.dot(fwd)
                lz = d.dot(up)
                # Only recess the front-facing skin in front of the orbital core
                if ly < -r_eye * 0.85 or ly > r_eye * 1.8:
                    continue
                ell = math.sqrt((lx / max(1e-6, rx)) ** 2 + (lz / max(1e-6, rz)) ** 2)
                if ell >= 1.0:
                    continue
                # Smooth concave spherical bowl behind eyeball
                radial_sq = lx * lx + lz * lz
                bowl_y = -math.sqrt(max(0.0, r_clear * r_clear - min(r_clear * r_clear, radial_sq)))
                # Keep interior tucked well back so eyeball sits forward & clear of back wall
                target_y = min(bowl_y, -r_eye * 0.65 * (1.0 - ell * 0.5))
                if ly > target_y:
                    # Smooth falloff across rim [0.68 .. 1.0]
                    w = 1.0 - _smoothstep(0.62, 1.0, ell)
                    delta = min(recess_max * 1.45, ly - target_y) * w
                    v.co = v.co - fwd * delta
                    moved_verts.append(v)
                    verts_moved += 1

            # Gentle tangential smoothing strictly on moved interior verts (keeps sharp brow untouched)
            if moved_verts:
                moved_set = set(moved_verts)
                for _ in range(4):
                    updates = []
                    for v in moved_verts:
                        d = v.co - ctr
                        ell = math.sqrt((d.dot(right) / max(1e-6, rx)) ** 2 + (d.dot(up) / max(1e-6, rz)) ** 2)
                        if ell > 0.94:
                            continue
                        nbs = [e.other_vert(v).co for e in v.link_edges]
                        if len(nbs) >= 3:
                            avg = sum(nbs, Vector((0.0, 0.0, 0.0))) / len(nbs)
                            updates.append((v, v.co.lerp(avg, 0.40)))
                    for v, nco in updates:
                        v.co = nco

                # Tag deeply recessed cavity faces with dark socket lining material
                bm.faces.ensure_lookup_table()
                for f in bm.faces:
                    if sum(1 for v in f.verts if v in moved_set) >= 2:
                        fc = f.calc_center_median()
                        d = fc - ctr
                        ell = math.sqrt((d.dot(right) / max(1e-6, rx)) ** 2 + (d.dot(up) / max(1e-6, rz)) ** 2)
                        if ell < 0.72 and d.dot(fwd) < r_eye * 0.05:
                            f.material_index = socket_mat_idx
                            socket_faces += 1

        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()
    return {"orbital_verts_recessed": verts_moved, "orbital_socket_faces": socket_faces}


def _build_capsule_loft_mesh(
    name: str,
    slices: list[tuple[float, float, float, float, float]],
    ring_segs: int = 24,
) -> bpy.types.Object:
    """Build a closed, watertight super-ellipse loft mesh along Y.

    Each slice is `(y, center_z, half_width_x, half_height_z, super_exp)`.
    """
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    for y, cz, hw, hh, p_exp in slices:
        hw_s = max(1e-4, float(hw))
        hh_s = max(1e-4, float(hh))
        ring: list[bmesh.types.BMVert] = []
        for k in range(ring_segs):
            ang = 2.0 * math.pi * k / float(ring_segs)
            ca, sa = math.cos(ang), math.sin(ang)
            sx = (1.0 if ca >= 0 else -1.0) * (abs(ca) ** p_exp) * hw_s
            sz = (1.0 if sa >= 0 else -1.0) * (abs(sa) ** p_exp) * hh_s
            ring.append(bm.verts.new((sx, float(y), float(cz) + sz)))
        rings.append(ring)

    # Connect rings
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for k in range(ring_segs):
            kn = (k + 1) % ring_segs
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    # Cap front & back ends cleanly
    cf_y, cf_z = slices[0][0], slices[0][1]
    vf = bm.verts.new((0.0, float(cf_y), float(cf_z)))
    for k in range(ring_segs):
        kn = (k + 1) % ring_segs
        bm.faces.new((rings[0][kn], rings[0][k], vf))

    cb_y, cb_z = slices[-1][0], slices[-1][1]
    vb = bm.verts.new((0.0, float(cb_y), float(cb_z)))
    for k in range(ring_segs):
        kn = (k + 1) % ring_segs
        bm.faces.new((rings[-1][k], rings[-1][kn], vb))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _carve_curved_mouth_and_oral_cavity(
    obj: bpy.types.Object,
    jaw_spec: dict[str, Any],
    interior_mat: bpy.types.Material,
) -> dict[str, Any]:
    """Carve zero-gap curved lip seam + inset oral vault + lip-roll thickness via watertight booleans."""
    seam_pts = jaw_spec.get("mouth_seam_points_yz") or []
    if len(seam_pts) < 2:
        raise ValueError("jaw_spec.mouth_seam_points_yz requires at least 2 points.")
    pts_sorted = sorted(seam_pts, key=lambda p: p[0])
    y_tip = float(pts_sorted[0][0])
    y_corner = float(jaw_spec.get("mouth_corner_y", pts_sorted[-1][0]))
    # Enforce razor-thin closed neutral seam so zero resting mouth gap appears!
    slit_hh = min(0.00055, max(0.00022, float(jaw_spec.get("slit_half_height_m", 0.0004))))
    lip_wall = max(0.013, float(jaw_spec.get("lip_wall_thickness_m", 0.015)))
    lip_roll = float(jaw_spec.get("lip_roll_inset_m", 0.0032))
    cav_h = float(jaw_spec.get("oral_cavity_height_m", 0.068))
    cav_w = float(jaw_spec.get("oral_cavity_width_m", 0.140))
    throat_d = float(jaw_spec.get("throat_depth_m", 0.09))
    w_prof = jaw_spec.get("mouth_width_profile") or []
    up_prof = jaw_spec.get("upper_mouth_width_profile") or w_prof
    lo_prof = jaw_spec.get("lower_mouth_width_profile") or w_prof

    def _safe_hw(yv: float, fallback: float) -> float:
        uw = _eval_width_profile(up_prof, yv, fallback)
        lw = _eval_width_profile(lo_prof, yv, fallback)
        return max(0.012, min(uw, lw))

    mat_idx = len(obj.data.materials)
    obj.data.materials.append(interior_mat)

    # 1. Exterior Curved Lip Seam Cutter — full width to y_corner - 0.032 so cheek spikes stay uncut!
    slit_cut_hh = max(0.0011, min(0.0016, float(jaw_spec.get("slit_half_height_m", 0.0012)) * 2.5 if float(jaw_spec.get("slit_half_height_m", 0.0012)) < 0.0008 else float(jaw_spec.get("slit_half_height_m", 0.0012))))
    slit_slices: list[tuple[float, float, float, float, float]] = []
    n_slit = 28
    y_slit_end = y_corner - 0.032
    for i in range(n_slit):
        t = i / float(n_slit - 1)
        yv = (y_tip - 0.020) + t * (y_slit_end - (y_tip - 0.020))
        zv = _eval_seam_z(pts_sorted, yv)
        hw_ext = max(_eval_width_profile(up_prof, yv, cav_w * 0.52), _eval_width_profile(lo_prof, yv, cav_w * 0.48))
        hw_in = _safe_hw(yv, cav_w * 0.48)
        corner_taper = 1.0 - _smoothstep(0.76, 1.0, t)
        hw = max(0.010, (hw_ext + 0.011) * corner_taper + (hw_in * 0.52) * (1.0 - corner_taper))
        hh = max(0.00045, slit_cut_hh * (0.35 + 0.65 * corner_taper))
        slit_slices.append((yv, zv, hw, hh, 0.80))

    slit_cutter = _build_capsule_loft_mesh("_ForgeMouthSlitCutter", slit_slices, ring_segs=24)
    slit_cutter.data.materials.append(interior_mat)

    # 2. Inner Oral Vault + Thick Inner Cheeks + Tapered Throat Pouch (inset generously by lip_wall!)
    vault_slices: list[tuple[float, float, float, float, float]] = []
    y_v0 = y_tip + lip_wall * 1.35
    y_v1 = y_corner + throat_d * 0.85
    n_vault = 26
    for i in range(n_vault):
        t = i / float(n_vault - 1)
        yv = y_v0 + t * (y_v1 - y_v0)
        zv = _eval_seam_z(pts_sorted, min(yv, y_corner))
        if yv <= y_corner:
            u = (yv - y_v0) / max(1e-6, y_corner - y_v0)
            front_open = _smoothstep(0.0, 0.30, u)
            hw_lim = _safe_hw(yv, cav_w * 0.44)
            hw = max(0.009, (hw_lim - lip_wall * 1.55) * (0.48 + 0.52 * front_open))
            hh = max(0.006, (cav_h * 0.46) * (0.46 + 0.54 * _smoothstep(0.0, 0.35, u)))
            cz = zv + 0.002 * front_open
        else:
            u = (yv - y_corner) / max(1e-6, throat_d * 0.85)
            taper = 1.0 - 0.62 * _smoothstep(0.0, 1.0, u)
            hw_back = _safe_hw(y_corner, cav_w * 0.40) - lip_wall * 1.65
            hw = max(0.011, max(0.018, hw_back * 0.78) * taper)
            hh = max(0.010, (cav_h * 0.42) * taper)
            cz = zv - 0.018 * _smoothstep(0.0, 1.0, u)
        vault_slices.append((yv, cz, hw, hh, 0.86))

    vault_cutter = _build_capsule_loft_mesh("_ForgeOralVaultCutter", vault_slices, ring_segs=26)
    vault_cutter.data.materials.append(interior_mat)

    used_solvers: list[str] = []
    for cutter in (slit_cutter, vault_cutter):
        solver_ok = None
        for solver in ("EXACT", "MANIFOLD", "FLOAT"):
            mod = obj.modifiers.new(name=f"Cut_{cutter.name}", type="BOOLEAN")
            try:
                mod.operation = "DIFFERENCE"
                mod.solver = solver
                mod.object = cutter
                if solver == "EXACT":
                    mod.use_self = False
                    mod.use_hole_tolerant = True
                geometry_ops.deselect_all()
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.modifier_apply(modifier=mod.name)
                solver_ok = solver
                break
            except Exception:
                if mod.name in obj.modifiers:
                    obj.modifiers.remove(mod)
        if solver_ok is None:
            bpy.data.objects.remove(slit_cutter, do_unlink=True)
            bpy.data.objects.remove(vault_cutter, do_unlink=True)
            raise RuntimeError(f"Boolean difference failed for {cutter.name} across all solvers.")
        used_solvers.append(solver_ok)
        bpy.data.objects.remove(cutter, do_unlink=True)

    # 3. Localized deformation-friendly refinement + anatomical lip-roll rounding & closed kiss-contact
    bm_s = bmesh.new()
    rolled_verts = 0
    try:
        bm_s.from_mesh(obj.data)
        bm_s.edges.ensure_lookup_table()
        sub_e = []
        for e in bm_s.edges:
            mid = 0.5 * (e.verts[0].co + e.verts[1].co)
            if (y_tip - 0.014) <= mid.y <= (y_corner + 0.032) and abs(mid.x) <= cav_w * 0.88:
                zs = _eval_seam_z(pts_sorted, min(mid.y, y_corner))
                if abs(mid.z - zs) <= cav_h * 0.65 and e.calc_length() > 0.016:
                    sub_e.append(e)
        if sub_e:
            bmesh.ops.subdivide_edges(bm_s, edges=sub_e, cuts=1, use_grid_fill=True)

        # Keep the 1.2mm boolean cut cleanly separated here so connectivity-based jaw weighting
        # NEVER misclassifies a lower-lip vertex as Head! We kiss the already-weighted rim closed
        # immediately AFTER skinning. Only record rolled inward lip margin vertices here.
        bm_s.verts.ensure_lookup_table()
        lip_band: list[bmesh.types.BMVert] = []
        for v in bm_s.verts:
            p = v.co
            if not ((y_tip - 0.012) <= p.y <= (y_corner - 0.004)):
                continue
            hw_lim = _safe_hw(p.y, cav_w * 0.50)
            if abs(p.x) > hw_lim + 0.012:
                continue
            zs = _eval_seam_z(pts_sorted, min(p.y, y_corner))
            dz = p.z - zs
            if abs(dz) <= 0.0075:
                if lip_roll > 0.0 and any(f.material_index == mat_idx for f in v.link_faces):
                    inward = Vector((-p.x * 0.30, 0.12, 0.0))
                    if inward.length > 1e-6:
                        w_lip = 1.0 - _smoothstep(0.001, 0.0075, abs(dz))
                        p += inward.normalized() * (lip_roll * 0.22 * w_lip)
                lip_band.append(v)
                rolled_verts += 1

        # Clean tiny boolean seam degenerates safely (NO smoothing across slit!)
        repair_ops._collapse_degenerates_manifold_safe(bm_s, area_eps=1e-12, edge_eps=1e-6, max_passes=4)
        stats = _count_bm_topology(bm_s)
        bm_s.normal_update()
        bm_s.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm_s.free()

    return {
        "mouth_boolean_solvers": used_solvers,
        "mouth_interior_mat_idx": mat_idx,
        "lip_rolled_verts": rolled_verts,
        "post_mouth_topology": stats,
    }


def _build_buccal_cheek_folds(
    jaw_spec: dict[str, Any],
    interior_mat: bpy.types.Material,
) -> dict[str, bpy.types.Object]:
    """Build continuous bilateral inner-cheek buccal membranes closing side mouth openings.

    Anchored from upper palate wall (Head) to lower mandible wall (Jaw) across the rear 62%
    of the mouth opening. Tucks softly inward when closed; stretches smoothly into dark curved
    inner cheeks when the jaw opens 18-36 deg — zero see-through holes or vertical cheek strips!
    """
    seam_pts = sorted(jaw_spec.get("mouth_seam_points_yz") or [], key=lambda p: p[0])
    if len(seam_pts) < 2:
        return {}
    y_tip = float(seam_pts[0][0])
    y_corner = float(jaw_spec.get("mouth_corner_y", seam_pts[-1][0]))
    lip_wall = max(0.013, float(jaw_spec.get("lip_wall_thickness_m", 0.015)))
    cav_h = float(jaw_spec.get("oral_cavity_height_m", 0.068))
    cav_w = float(jaw_spec.get("oral_cavity_width_m", 0.140))
    throat_d = float(jaw_spec.get("throat_depth_m", 0.09))
    w_prof = jaw_spec.get("mouth_width_profile") or []
    up_prof = jaw_spec.get("upper_mouth_width_profile") or w_prof
    lo_prof = jaw_spec.get("lower_mouth_width_profile") or w_prof

    def _safe_hw(yv: float) -> float:
        return max(
            0.012,
            min(
                _eval_width_profile(up_prof, yv, cav_w * 0.45),
                _eval_width_profile(lo_prof, yv, cav_w * 0.45),
            ),
        )

    y_start = y_tip + 0.48 * max(0.05, y_corner - y_tip)
    y_end = y_corner - 0.006
    n_y = 14
    n_v = 10  # bottom (mandible) -> top (palate)
    thick = max(0.0032, lip_wall * 0.26)
    created: dict[str, bpy.types.Object] = {}

    for tag, sign in (("Cheek_Inner_L", 1.0), ("Cheek_Inner_R", -1.0)):
        bm = bmesh.new()
        in_grid: list[list[bmesh.types.BMVert]] = []
        out_grid: list[list[bmesh.types.BMVert]] = []
        for iy in range(n_y + 1):
            ty = iy / float(n_y)  # 0 = anterior mid-mouth edge, 1 = deep rear corner wall
            yv = y_start + ty * (y_end - y_start)
            zs = _eval_seam_z(seam_pts, min(yv, y_corner))
            # Tuck STRICTLY INSIDE the real oral vault width (zero lateral cheek/neck poke!)
            hw_vault = max(0.012, _safe_hw(min(yv, y_corner)) - lip_wall * 2.15) * 0.78
            back_taper = 1.0 - 0.30 * _smoothstep(0.65, 1.0, ty)
            z_span = cav_h * (0.34 + 0.05 * ty) * (1.0 - 0.22 * _smoothstep(0.72, 1.0, ty))
            row_in: list[bmesh.types.BMVert] = []
            row_out: list[bmesh.types.BMVert] = []
            for iv in range(n_v + 1):
                tv = iv / float(n_v)
                zv = zs + (tv - 0.5) * 2.0 * z_span
                mid_bow = math.sin(tv * math.pi) * (0.010 * (1.0 - 0.35 * ty))
                ant_tuck = (1.0 - _smoothstep(0.0, 0.36, ty)) * 0.014
                x_core = max(0.010, hw_vault * back_taper - mid_bow - ant_tuck)
                x_in = sign * max(0.008, x_core - thick * 0.5)
                x_out = sign * max(0.010, x_core + thick * 0.5)
                row_in.append(bm.verts.new((x_in, yv, zv)))
                row_out.append(bm.verts.new((x_out, yv, zv)))
            in_grid.append(row_in)
            out_grid.append(row_out)

        for iy in range(n_y):
            for iv in range(n_v):
                if sign > 0:
                    f1 = bm.faces.new((in_grid[iy][iv], in_grid[iy][iv + 1], in_grid[iy + 1][iv + 1], in_grid[iy + 1][iv]))
                    f2 = bm.faces.new((out_grid[iy][iv], out_grid[iy + 1][iv], out_grid[iy + 1][iv + 1], out_grid[iy][iv + 1]))
                else:
                    f1 = bm.faces.new((in_grid[iy][iv], in_grid[iy + 1][iv], in_grid[iy + 1][iv + 1], in_grid[iy][iv + 1]))
                    f2 = bm.faces.new((out_grid[iy][iv], out_grid[iy][iv + 1], out_grid[iy + 1][iv + 1], out_grid[iy + 1][iv]))
                f1.smooth = True
                f2.smooth = True

        # Stitch closed edges (zero open boundaries!)
        for iy in range(n_y):
            bm.faces.new((in_grid[iy][0], out_grid[iy][0], out_grid[iy + 1][0], in_grid[iy + 1][0]))
            bm.faces.new((in_grid[iy][n_v], in_grid[iy + 1][n_v], out_grid[iy + 1][n_v], out_grid[iy][n_v]))
        for iv in range(n_v):
            bm.faces.new((in_grid[0][iv], in_grid[0][iv + 1], out_grid[0][iv + 1], out_grid[0][iv]))
            bm.faces.new((in_grid[n_y][iv], out_grid[n_y][iv], out_grid[n_y][iv + 1], in_grid[n_y][iv + 1]))

        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        me = bpy.data.meshes.new(tag)
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new(tag, me)
        obj.data.materials.append(interior_mat)
        bpy.context.scene.collection.objects.link(obj)
        created[tag] = obj
    return created


def _create_uv_eyeball(
    name: str,
    center_bl: list[float],
    radius: float,
    gaze_yaw_outward_deg: float,
    gaze_pitch_deg: float,
    side_sign: float,
    eye_mat: bpy.types.Material,
    segments: int = 32,
    rings: int = 24,
) -> bpy.types.Object:
    """Create a smooth UV-mapped eyeball facing Blender -Y rotated by outward gaze & pitch."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    verts_grid: list[list[bmesh.types.BMVert]] = []
    for iy in range(rings + 1):
        v = iy / float(rings)
        lat = (0.5 - v) * math.pi  # +pi/2 (top) -> -pi/2 (bottom)
        clat, slat = math.cos(lat), math.sin(lat)
        row: list[bmesh.types.BMVert] = []
        for ix in range(segments + 1):
            u = ix / float(segments)
            lon = (u - 0.5) * 2.0 * math.pi  # 0 at u=0.5 -> faces Blender -Y!
            x = radius * clat * math.sin(lon)
            y = -radius * clat * math.cos(lon)
            z = radius * slat
            row.append(bm.verts.new((x, y, z)))
        verts_grid.append(row)

    for iy in range(rings):
        for ix in range(segments):
            v00 = verts_grid[iy][ix]
            v10 = verts_grid[iy][ix + 1]
            v01 = verts_grid[iy + 1][ix]
            v11 = verts_grid[iy + 1][ix + 1]
            f = bm.faces.new((v00, v01, v11, v10))
            f.smooth = True
            uvs = [
                (ix / float(segments), 1.0 - iy / float(rings)),
                (ix / float(segments), 1.0 - (iy + 1) / float(rings)),
                ((ix + 1) / float(segments), 1.0 - (iy + 1) / float(rings)),
                ((ix + 1) / float(segments), 1.0 - iy / float(rings)),
            ]
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv

    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(eye_mat)

    right, fwd, up = _eye_local_basis(gaze_yaw_outward_deg, gaze_pitch_deg, side_sign)
    # Local basis columns: X=right, Y=-fwd (since iris pole was built at local -Y), Z=up
    rot_m = Matrix((
        (right.x, -fwd.x, up.x, 0.0),
        (right.y, -fwd.y, up.y, 0.0),
        (right.z, -fwd.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    obj.matrix_world = Matrix.Translation(Vector(tuple(float(x) for x in center_bl))) @ rot_m
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _create_concentric_eyelid(
    name: str,
    center_bl: list[float],
    r_eye: float,
    thickness_ratio: float,
    is_upper: bool,
    coverage: float,
    orbital_yaw_outward_deg: float,
    orbital_pitch_deg: float,
    arch_skew_deg: float,
    side_sign: float,
    lid_mat: bpy.types.Material,
    *,
    recess_inset_ratio: float = 0.08,
    n_az: int = 24,
    n_el: int = 10,
) -> bpy.types.Object:
    """Create a sleek, tucked concentric spherical eyelid shell with clean UVs hugging the eyeball."""
    r_in = r_eye * (1.028 - float(recess_inset_ratio) * 0.12)
    r_out = r_in + r_eye * min(0.11, max(0.045, float(thickness_ratio)))
    az_max = math.radians(82.0)
    skew = math.radians(float(arch_skew_deg) * float(side_sign))

    cov_clamped = max(-0.20, min(0.75, float(coverage)))
    if is_upper:
        el_back = math.radians(146.0)
        el_rim_center = math.radians(46.0 * (1.0 - cov_clamped * 1.25))
    else:
        el_back = math.radians(-136.0)
        el_rim_center = math.radians(-44.0 * (1.0 - cov_clamped * 1.20))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    outer_grid: list[list[bmesh.types.BMVert]] = []
    inner_grid: list[list[bmesh.types.BMVert]] = []
    for ie in range(n_el + 1):
        tv = ie / float(n_el)  # 0 = back edge inside socket, 1 = visible front eyelid rim
        # Feather outer thickness down slightly toward rear socket flange so lid blends under brow rim
        rear_taper = 0.55 + 0.45 * _smoothstep(0.0, 0.55, tv)
        o_row: list[bmesh.types.BMVert] = []
        i_row: list[bmesh.types.BMVert] = []
        for ia in range(n_az + 1):
            tu = ia / float(n_az)
            az = -az_max + tu * (2.0 * az_max)
            u_norm = (tu - 0.5) * 2.0
            arch_drop = (u_norm ** 2)
            skew_off = math.sin(skew) * u_norm * (0.20 if is_upper else 0.08)
            if is_upper:
                el_rim = el_rim_center * (1.0 - 0.92 * arch_drop) - skew_off
                el = el_back + tv * (el_rim - el_back)
            else:
                el_rim = el_rim_center * (1.0 - 0.88 * arch_drop) - skew_off * 0.5
                el = el_back + tv * (el_rim - el_back)
            # Soft rounded lid lip margin without bulging goggle cap
            rim_bulge = 1.0 + 0.015 * (tv ** 4)
            ce, se = math.cos(el), math.sin(el)
            ca, sa = math.cos(az), math.sin(az)
            dir_v = Vector((sa, -ca * ce, ca * se))
            r_eff = r_in + (r_out * rim_bulge - r_in) * rear_taper
            o_row.append(bm.verts.new(dir_v * r_eff))
            i_row.append(bm.verts.new(dir_v * r_in))
        outer_grid.append(o_row)
        inner_grid.append(i_row)

    for ie in range(n_el):
        for ia in range(n_az):
            f_out = bm.faces.new((outer_grid[ie][ia], outer_grid[ie + 1][ia], outer_grid[ie + 1][ia + 1], outer_grid[ie][ia + 1]))
            f_out.smooth = True
            uvs = [
                (ia / float(n_az), ie / float(n_el)),
                (ia / float(n_az), (ie + 1) / float(n_el)),
                ((ia + 1) / float(n_az), (ie + 1) / float(n_el)),
                ((ia + 1) / float(n_az), ie / float(n_el)),
            ]
            for lp, uv in zip(f_out.loops, uvs):
                lp[uv_layer].uv = uv
            f_in = bm.faces.new((inner_grid[ie][ia], inner_grid[ie][ia + 1], inner_grid[ie + 1][ia + 1], inner_grid[ie + 1][ia]))
            f_in.smooth = True

    for ia in range(n_az):
        f_rim = bm.faces.new((outer_grid[n_el][ia], inner_grid[n_el][ia], inner_grid[n_el][ia + 1], outer_grid[n_el][ia + 1]))
        f_rim.smooth = True
        bm.faces.new((outer_grid[0][ia], outer_grid[0][ia + 1], inner_grid[0][ia + 1], inner_grid[0][ia]))
    for ie in range(n_el):
        bm.faces.new((outer_grid[ie][0], inner_grid[ie][0], inner_grid[ie + 1][0], outer_grid[ie + 1][0]))
        bm.faces.new((outer_grid[ie][n_az], outer_grid[ie + 1][n_az], inner_grid[ie + 1][n_az], inner_grid[ie][n_az]))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(lid_mat)

    right, fwd, up = _eye_local_basis(orbital_yaw_outward_deg, orbital_pitch_deg, side_sign)
    rot_m = Matrix((
        (right.x, -fwd.x, up.x, 0.0),
        (right.y, -fwd.y, up.y, 0.0),
        (right.z, -fwd.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    obj.matrix_world = Matrix.Translation(Vector(tuple(float(x) for x in center_bl))) @ rot_m
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _build_internal_anatomy(
    jaw_spec: dict[str, Any],
    int_spec: dict[str, Any],
    gum_mat: bpy.types.Material,
    teeth_mat: bpy.types.Material,
    tongue_mat: bpy.types.Material,
) -> dict[str, bpy.types.Object]:
    """Build mandible-fitted scalloped gums, anatomically varied interlocking teeth & muscular tongue."""
    seam_pts = sorted(jaw_spec.get("mouth_seam_points_yz") or [], key=lambda p: p[0])
    y_tip = float(seam_pts[0][0])
    y_corner = float(jaw_spec.get("mouth_corner_y", seam_pts[-1][0]))
    lip_wall = max(0.013, float(jaw_spec.get("lip_wall_thickness_m", 0.015)))
    cav_h = float(jaw_spec.get("oral_cavity_height_m", 0.068))
    cav_w = float(jaw_spec.get("oral_cavity_width_m", 0.140))
    w_prof = jaw_spec.get("mouth_width_profile") or []
    up_prof = jaw_spec.get("upper_mouth_width_profile") or w_prof
    lo_prof = jaw_spec.get("lower_mouth_width_profile") or w_prof

    def _safe_inner_hw(yv: float, is_upper: bool) -> float:
        uw = _eval_width_profile(up_prof, yv, cav_w * 0.44)
        lw = _eval_width_profile(lo_prof, yv, cav_w * 0.40)
        # Always fit strictly inside the narrower jaw so lower gums NEVER poke behind mouth corners!
        base = min(uw, lw) if not is_upper else min(uw, lw * 1.05)
        inset = lip_wall * (2.05 if is_upper else 2.80)
        return max(0.008, base - inset)

    dental_style = str(int_spec.get("dental_style", "reptilian_conical"))
    n_up = int(int_spec.get("upper_tooth_count", 16))
    n_lo = int(int_spec.get("lower_tooth_count", 14))
    tooth_len = float(int_spec.get("tooth_length_m", 0.024))
    tooth_r = float(int_spec.get("tooth_radius_m", 0.0056))
    inward_curve = float(int_spec.get("tooth_inward_curve", 0.25))
    gum_t = max(0.007, float(int_spec.get("gum_thickness_m", 0.011)))

    # 1. Contoured Upper & Lower Gum Collars seated snugly along visible oral margins
    def _arch_point(u_side: float, is_upper: bool) -> tuple[Vector, Vector]:
        abs_u = abs(u_side)
        y_start = y_tip + lip_wall * (2.25 if is_upper else 3.45)
        y_end = y_corner - (max(0.068, lip_wall * 3.6) if is_upper else max(0.110, lip_wall * 5.8))
        y_span = max(0.025, y_end - y_start)
        yv = y_start + (abs_u ** 1.15) * y_span
        hw_max = _safe_inner_hw(yv, is_upper)
        xv = math.copysign(1.0, u_side) * (abs_u ** 0.78) * hw_max if abs_u > 1e-6 else 0.0
        zv_seam = _eval_seam_z(seam_pts, yv)
        # Keep lower gums slightly raised and tucked inside jaw wall so zero red gum pokes beneath chin/cheek
        offset_z = (cav_h * 0.14) if is_upper else -(cav_h * 0.14)
        inward_dir = Vector((-xv, 0.0, 0.0))
        if inward_dir.length > 1e-6:
            inward_dir.normalize()
        return Vector((xv, yv, zv_seam + offset_z)), inward_dir

    created: dict[str, bpy.types.Object] = {}

    # 1. Contoured Upper & Lower Gum Collars (deeply anchored inward/upward into jaws)
    for tag, is_up in (("Gums_Upper", True), ("Gums_Lower", False)):
        bm_g = bmesh.new()
        n_arc = 26
        n_sec = 12
        rings: list[list[bmesh.types.BMVert]] = []
        for i in range(n_arc + 1):
            u = -1.0 + 2.0 * i / float(n_arc)
            pt, in_d = _arch_point(u, is_up)
            u_next = min(1.0, u + 0.05)
            u_prev = max(-1.0, u - 0.05)
            tan = (_arch_point(u_next, is_up)[0] - _arch_point(u_prev, is_up)[0]).normalized()
            up_v = Vector((0.0, 0.0, 1.0))
            lat_v = tan.cross(up_v).normalized()
            # Taper smoothly at posterior ends so gum ridge blends cleanly into jaw wall
            end_taper = 0.62 + 0.38 * (1.0 - (abs(u) ** 2.2))
            ring = []
            for k in range(n_sec):
                a = 2.0 * math.pi * k / float(n_sec)
                r_lat = gum_t * 0.85 * end_taper
                r_z = gum_t * 1.05 * end_taper
                # Offset gum flange slightly into palate/mandible floor so roots appear embedded
                base_shift = up_v * (gum_t * (0.35 if is_up else -0.15)) + in_d * (gum_t * 0.55)
                pos = pt + base_shift + lat_v * (math.cos(a) * r_lat) + up_v * (math.sin(a) * r_z)
                ring.append(bm_g.verts.new(pos))
            rings.append(ring)
        for i in range(n_arc):
            for k in range(n_sec):
                kn = (k + 1) % n_sec
                f = bm_g.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
                f.smooth = True
        for r_end, rev in ((rings[0], True), (rings[-1], False)):
            c_pt = sum((v.co for v in r_end), Vector((0, 0, 0))) / len(r_end)
            vc = bm_g.verts.new(c_pt)
            for k in range(n_sec):
                kn = (k + 1) % n_sec
                bm_g.faces.new((r_end[kn], r_end[k], vc) if rev else (r_end[k], r_end[kn], vc))
        bmesh.ops.recalc_face_normals(bm_g, faces=list(bm_g.faces))
        me_g = bpy.data.meshes.new(tag)
        bm_g.to_mesh(me_g)
        bm_g.free()
        obj_g = bpy.data.objects.new(tag, me_g)
        obj_g.data.materials.append(gum_mat)
        bpy.context.scene.collection.objects.link(obj_g)
        created[tag] = obj_g

    # 2. Anatomically Grouped, Varied, Elliptical Curved Interlocking Teeth
    max_safe_len = max(0.010, cav_h * 0.56)
    for tag, is_up, count in (("Teeth_Upper", True, n_up), ("Teeth_Lower", False, n_lo)):
        bm_t = bmesh.new()
        if count > 0 and dental_style != "none":
            for ti in range(count):
                # Stagger lower teeth slightly relative to upper teeth for believable interlocking bite
                u_span = 0.84 if is_up else 0.80
                u_raw = 0.0 if count == 1 else (-u_span + 2.0 * u_span * ti / float(count - 1))
                phase = 0.0 if is_up else (0.025 if ti % 2 == 0 else -0.025)
                u = max(-0.88, min(0.88, u_raw + phase))
                au = abs(u)
                base_pt, in_d = _arch_point(u, is_up)
                # Deterministic organic micro-variation (no sterile CAD array!)
                h_seed = math.sin(ti * 12.9898 + (7.1 if is_up else 3.3))
                var_len = 0.90 + 0.16 * (0.5 + 0.5 * h_seed)
                var_tilt = 0.06 * math.cos(ti * 7.23 + (1.7 if is_up else 0.4))

                if dental_style == "reptilian_conical":
                    # Grouped dentition: compact incisors (|u|<0.18), fierce curved fangs (~0.32),
                    # stouter recurved posterior teeth (|u|>0.50)
                    if au < 0.19:
                        role_len, role_rx, role_ry = 0.68, 0.78, 0.88
                    elif au < 0.42:
                        role_len, role_rx, role_ry = 1.48 * math.exp(-((au - 0.30) / 0.13) ** 2) + 0.30, 1.08, 1.32
                        role_len = min(1.52, max(0.85, role_len))
                    else:
                        role_len = max(0.45, 0.92 - 0.52 * ((au - 0.42) / 0.46))
                        role_rx = 0.86 + 0.18 * (au - 0.42)
                        role_ry = 1.02 + 0.25 * (au - 0.42)
                    l_cur = min(max_safe_len * 1.15, tooth_len * role_len * var_len * (1.0 if is_up else 0.88))
                    rx_cur = tooth_r * role_rx * (0.95 if is_up else 0.86)
                    ry_cur = tooth_r * role_ry * (0.95 if is_up else 0.86)
                else:
                    # Humanoid arch: wider flatter incisors, slightly pointed canines, broader molars
                    if au < 0.24:
                        role_len, role_rx, role_ry = 0.92, 1.15, 0.55
                    elif au < 0.40:
                        role_len, role_rx, role_ry = 1.08, 0.85, 0.85
                    else:
                        role_len, role_rx, role_ry = 0.78, 1.10, 1.12
                    l_cur = min(max_safe_len * 0.75, tooth_len * role_len * var_len)
                    rx_cur = tooth_r * role_rx
                    ry_cur = tooth_r * role_ry

                dir_z = -1.0 if is_up else 1.0
                root_pt = base_pt + Vector((0.0, 0.0, dir_z * gum_t * 0.18))
                n_rings = 6
                n_seg = 12
                t_rings: list[list[bmesh.types.BMVert]] = []
                for ir in range(n_rings):
                    s = ir / float(n_rings - 1)
                    if dental_style == "reptilian_conical":
                        # Thickened gingival neck tapering gracefully to slightly curved oval fang tip
                        taper_r = max(0.00045, 1.0 - 0.90 * (s ** 1.18))
                    else:
                        taper_r = max(0.0008, 1.0 - 0.18 * (s ** 2.0))
                    r_x = rx_cur * taper_r
                    r_y = ry_cur * taper_r
                    recurved = Vector((var_tilt * l_cur * s, l_cur * inward_curve * (s ** 1.85), 0.0))
                    recurved += in_d * (l_cur * inward_curve * 0.48 * (s ** 1.75))
                    c_r = root_pt + Vector((0.0, 0.0, dir_z * l_cur * s)) + recurved
                    ring = []
                    for k in range(n_seg):
                        a = 2.0 * math.pi * k / float(n_seg)
                        ring.append(bm_t.verts.new(c_r + Vector((math.cos(a) * r_x, math.sin(a) * r_y, 0.0))))
                    t_rings.append(ring)
                for ir in range(n_rings - 1):
                    for k in range(n_seg):
                        kn = (k + 1) % n_seg
                        f = bm_t.faces.new((t_rings[ir][k], t_rings[ir][kn], t_rings[ir + 1][kn], t_rings[ir + 1][k]))
                        f.smooth = True
                tip_v = bm_t.verts.new(
                    root_pt
                    + Vector((var_tilt * l_cur * 1.05, l_cur * inward_curve * 1.08, dir_z * l_cur * 1.04))
                    + in_d * (l_cur * inward_curve * 0.54)
                )
                for k in range(n_seg):
                    kn = (k + 1) % n_seg
                    bm_t.faces.new((t_rings[-1][k], t_rings[-1][kn], tip_v))
                rc_v = bm_t.verts.new(root_pt - Vector((0.0, 0.0, dir_z * gum_t * 0.25)))
                for k in range(n_seg):
                    kn = (k + 1) % n_seg
                    bm_t.faces.new((t_rings[0][kn], t_rings[0][k], rc_v))

        bmesh.ops.recalc_face_normals(bm_t, faces=list(bm_t.faces))
        me_t = bpy.data.meshes.new(tag)
        bm_t.to_mesh(me_t)
        bm_t.free()
        obj_t = bpy.data.objects.new(tag, me_t)
        obj_t.data.materials.append(teeth_mat)
        bpy.context.scene.collection.objects.link(obj_t)
        created[tag] = obj_t

    # 3. Fuller Muscular Base-Anchored Tongue (seated prominently on lower mouth floor!)
    if bool(int_spec.get("tongue_enabled", True)):
        t_len = float(int_spec.get("tongue_length_m", 0.21))
        t_w = max(float(int_spec.get("tongue_width_m", 0.072)), cav_w * 0.48)
        t_h = max(float(int_spec.get("tongue_thickness_m", 0.032)), cav_h * 0.38)
        y_root = y_corner + 0.020
        y_front = max(y_tip + lip_wall * 2.15, y_root - t_len)
        z_root = _eval_seam_z(seam_pts, y_corner) - cav_h * 0.14
        bm_tg = bmesh.new()
        n_len = 22
        n_rad = 18
        tg_rings: list[list[bmesh.types.BMVert]] = []
        for il in range(n_len + 1):
            s = il / float(n_len)  # 0 = deep throat base, 1 = rounded/tapered tip
            yv = y_root + s * (y_front - y_root)
            # Gentle muscular dorsal arch visible in front, 3/4, and side roaring poses
            arch_lift = 0.014 * math.sin(s * math.pi * 0.88)
            zv = _eval_seam_z(seam_pts, min(yv, y_corner)) - cav_h * 0.11 + arch_lift
            if il == 0:
                zv = z_root - 0.006
            w_env = (1.02 + 0.16 * math.sin(s * math.pi * 0.72)) * (1.0 - 0.56 * (s ** 2.4))
            h_env = (1.16 - 0.52 * (s ** 1.65))
            w_s = max(0.008, (t_w * 0.5) * w_env)
            h_s = max(0.005, (t_h * 0.5) * h_env)
            ring = []
            for k in range(n_rad):
                a = 2.0 * math.pi * k / float(n_rad)
                ca, sa = math.cos(a), math.sin(a)
                # Pronounced anatomical dorsal midline sulcus on upper tongue surface
                groove = -0.0042 * (sa ** 2) * math.exp(-((ca / 0.34) ** 2)) * (1.0 - s * 0.45) if sa > 0 else 0.0
                # Slightly flatter underside resting on mouth floor
                z_local = sa * h_s * (1.0 if sa >= 0 else 0.72) + groove
                ring.append(bm_tg.verts.new((ca * w_s, yv, zv + z_local)))
            tg_rings.append(ring)
        for il in range(n_len):
            for k in range(n_rad):
                kn = (k + 1) % n_rad
                f = bm_tg.faces.new((tg_rings[il][k], tg_rings[il][kn], tg_rings[il + 1][kn], tg_rings[il + 1][k]))
                f.smooth = True
        for r_end, rev, off in ((tg_rings[0], True, 0.010), (tg_rings[-1], False, -0.005)):
            c_pt = sum((v.co for v in r_end), Vector((0, 0, 0))) / len(r_end) + Vector((0, off, 0))
            vc = bm_tg.verts.new(c_pt)
            for k in range(n_rad):
                kn = (k + 1) % n_rad
                bm_tg.faces.new((r_end[kn], r_end[k], vc) if rev else (r_end[k], r_end[kn], vc))
        bmesh.ops.recalc_face_normals(bm_tg, faces=list(bm_tg.faces))
        me_tg = bpy.data.meshes.new("Tongue")
        bm_tg.to_mesh(me_tg)
        bm_tg.free()
        obj_tg = bpy.data.objects.new("Tongue", me_tg)
        obj_tg.data.materials.append(tongue_mat)
        bpy.context.scene.collection.objects.link(obj_tg)
        created["Tongue"] = obj_tg

    return created


def _create_facial_armature_and_skin(
    base_obj: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    plan_dict: dict[str, Any],
) -> tuple[bpy.types.Object, list[str], dict[str, Any]]:
    """Build Godot-compatible FacialRig armature and bind exact analytical skin weights."""
    eye_spec = plan_dict["eye_spec"]
    jaw_spec = plan_dict.get("jaw_spec") or {}
    head_frame = plan_dict["head_frame"]
    jaw_enabled = bool(jaw_spec.get("enabled", False))
    r_eye = float(eye_spec["eyeball_radius"])

    arm_data = bpy.data.armatures.new("FacialRig_Data")
    arm_obj = bpy.data.objects.new("FacialRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    geometry_ops.deselect_all()
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    b_root = eb.new("Root")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.25))

    neck_z = float(head_frame["bounds_min_bl"][2])
    hx, hy = float(head_frame["origin_bl"][0]), float(head_frame["origin_bl"][1])
    b_head = eb.new("Head")
    b_head.head = Vector((hx, hy, neck_z))
    b_head.tail = Vector((hx, hy, float(head_frame["bounds_max_bl"][2]) * 0.92))
    b_head.parent = b_root

    def _add_aligned_bone(bname: str, head_pt: Vector, fwd_vec: Vector, length: float, parent: bpy.types.EditBone) -> bpy.types.EditBone:
        b = eb.new(bname)
        b.head = head_pt.copy()
        b.tail = head_pt + fwd_vec.normalized() * float(length)
        b.align_roll(Vector((0.0, 0.0, 1.0)))
        b.parent = parent
        return b

    gaze_yaw = float(eye_spec.get("gaze_yaw_outward_deg", 16.0))
    gaze_pitch = float(eye_spec.get("gaze_pitch_deg", 0.0))
    orb_yaw = float(eye_spec.get("orbital_yaw_outward_deg", 28.0))
    for suffix, key, sign in (("L", "left_center_bl", 1.0), ("R", "right_center_bl", -1.0)):
        ctr = Vector(tuple(float(x) for x in eye_spec[key]))
        _, eye_fwd, _ = _eye_local_basis(gaze_yaw, gaze_pitch, sign)
        _, orb_fwd, _ = _eye_local_basis(orb_yaw, gaze_pitch, sign)
        _add_aligned_bone(f"Eye_{suffix}", ctr, eye_fwd, r_eye * 1.4, b_head)
        _add_aligned_bone(f"Eyelid_Upper_{suffix}", ctr, orb_fwd, r_eye * 1.6, b_head)
        _add_aligned_bone(f"Eyelid_Lower_{suffix}", ctr, orb_fwd, r_eye * 1.6, b_head)

    if jaw_enabled:
        jh = Vector(tuple(float(x) for x in jaw_spec["jaw_hinge_bl"]))
        b_jaw = _add_aligned_bone("Jaw", jh, Vector((0.0, -1.0, 0.0)), max(0.06, float(head_frame["head_depth"]) * 0.35), b_head)
        if "Tongue" in sub_objs:
            tg_verts = [sub_objs["Tongue"].matrix_world @ v.co for v in sub_objs["Tongue"].data.vertices]
            y_rear = max(v.y for v in tg_verts)
            y_front = min(v.y for v in tg_verts)
            z_mid = sum(v.z for v in tg_verts) / max(1, len(tg_verts))
            x_mid = sum(v.x for v in tg_verts) / max(1, len(tg_verts))
            p0 = Vector((x_mid, y_rear, z_mid))
            p1 = Vector((x_mid, y_rear + 0.36 * (y_front - y_rear), z_mid))
            p2 = Vector((x_mid, y_rear + 0.72 * (y_front - y_rear), z_mid))
            p3 = Vector((x_mid, y_front, z_mid))
            tb = eb.new("Tongue_Base")
            tb.head, tb.tail = p0, p1
            tb.align_roll(Vector((0.0, 0.0, 1.0)))
            tb.parent = b_jaw
            tm = eb.new("Tongue_Mid")
            tm.head, tm.tail = p1, p2
            tm.align_roll(Vector((0.0, 0.0, 1.0)))
            tm.parent = tb
            tt = eb.new("Tongue_Tip")
            tt.head, tt.tail = p2, p3
            tt.align_roll(Vector((0.0, 0.0, 1.0)))
            tt.parent = tm

    bone_names = [b.name for b in eb]
    bpy.ops.object.mode_set(mode="OBJECT")

    # Set XYZ rotation mode on all pose bones for clean glTF Action Slots compatibility
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # Empirically determine exact sign of local X rotation for Jaw DOWN and Eyelid CLOSE!
    def _test_bone_x_moves_z_down(bname: str) -> float:
        pb = arm_obj.pose.bones[bname]
        p_rest = arm_obj.matrix_world @ pb.tail
        pb.rotation_euler = Euler((0.15, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        p_rot = arm_obj.matrix_world @ pb.tail
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        return 1.0 if (p_rot.z - p_rest.z) < 0.0 else -1.0

    def _test_bone_z_moves_x_left(bname: str) -> float:
        pb = arm_obj.pose.bones[bname]
        p_rest = arm_obj.matrix_world @ pb.tail
        pb.rotation_euler = Euler((0.0, 0.0, 0.15), "XYZ")
        bpy.context.view_layer.update()
        p_rot = arm_obj.matrix_world @ pb.tail
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        # Anatomical left is +X
        return 1.0 if (p_rot.x - p_rest.x) > 0.0 else -1.0

    rot_signs: dict[str, float] = {
        "eye_pitch_down": _test_bone_x_moves_z_down("Eye_L"),
        "eye_yaw_left": _test_bone_z_moves_x_left("Eye_L"),
        "lid_pitch_down": _test_bone_x_moves_z_down("Eyelid_Upper_L"),
        "lid_lower_pitch_up": -_test_bone_x_moves_z_down("Eyelid_Lower_L"),
    }
    if jaw_enabled and "Jaw" in arm_obj.pose.bones:
        rot_signs["jaw_open_down"] = _test_bone_x_moves_z_down("Jaw")
    if "Tongue_Base" in arm_obj.pose.bones:
        rot_signs["tongue_pitch_down"] = _test_bone_x_moves_z_down("Tongue_Base")
        rot_signs["tongue_yaw_left"] = _test_bone_z_moves_x_left("Tongue_Base")

    # Verify exact sign for Eyelid_Upper_L closing downward over front (+Y_local) pole vs backward
    def _test_upper_lid_close_sign(bname: str) -> float:
        pb = arm_obj.pose.bones[bname]
        lid_o = sub_objs.get("Eyelid_Upper_L")
        if lid_o is None:
            return rot_signs["lid_pitch_down"]
        deps_t = bpy.context.evaluated_depsgraph_get()
        def _front_rim_z() -> float:
            oe = lid_o.evaluated_get(deps_t)
            me = oe.to_mesh()
            try:
                pts = [oe.matrix_world @ v.co for v in me.vertices]
                return min(p.z for p in pts)
            finally:
                oe.to_mesh_clear()
        z0 = _front_rim_z()
        pb.rotation_euler = Euler((0.45, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        deps_t.update()
        z_pos = _front_rim_z()
        pb.rotation_euler = Euler((-0.45, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        deps_t.update()
        z_neg = _front_rim_z()
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        # Pick the sign that drops the upper lid rim closest downward toward the equator
        return 1.0 if z_pos < z_neg else -1.0

    # 3. Skin main mesh BEFORE measuring evaluated lid sign
    s_lid_close = rot_signs["lid_pitch_down"]
    def _bind_rigid_obj(o: bpy.types.Object, bone_name: str) -> None:
        o.parent = arm_obj
        o.vertex_groups.clear()
        vg = o.vertex_groups.new(name=bone_name)
        vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
        mod = o.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj

    base_obj.parent = arm_obj
    base_obj.vertex_groups.clear()
    vg_head = base_obj.vertex_groups.new(name="Head")
    if jaw_enabled:
        vg_jaw = base_obj.vertex_groups.new(name="Jaw")
        seam_pts = jaw_spec.get("mouth_seam_points_yz") or []
        y_corner = float(jaw_spec.get("mouth_corner_y", 0.0))
        r_blend = float(jaw_spec.get("jaw_corner_blend_radius", 0.055))
        z_throat_min = float(jaw_spec.get("throat_blend_z_min", neck_z))
        cav_w = float(jaw_spec.get("oral_cavity_width_m", 0.140))
        max_x_jaw = max(0.05, cav_w * 0.90)
        y_max_jaw = y_corner + r_blend * 1.15

        # Connectivity-aware BFS jaw weighting: seed from anterior lower chin/mandible strictly
        # below the curved mouth seam, never crossing above the lip seam into upper snout/cheeks!
        mw = base_obj.matrix_world
        me_v = base_obj.data.vertices
        n_verts = len(me_v)
        world_pts = [mw @ v.co for v in me_v]
        adj: list[list[int]] = [[] for _ in range(n_verts)]
        for e in base_obj.data.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)

        eligible = [False] * n_verts
        seeds: list[int] = []
        for vi, wp in enumerate(world_pts):
            if wp.y > y_max_jaw or wp.z < z_throat_min or abs(wp.x) > max_x_jaw:
                continue
            z_seam = _eval_seam_z(seam_pts, min(wp.y, y_corner))
            if wp.z >= z_seam:
                continue
            eligible[vi] = True
            if wp.y < y_corner - r_blend * 0.28 and abs(wp.x) < max_x_jaw * 0.72 and wp.z > z_throat_min + 0.04:
                seeds.append(vi)

        reachable = [False] * n_verts
        q: deque[int] = deque()
        for sv in seeds:
            if not reachable[sv]:
                reachable[sv] = True
                q.append(sv)
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if eligible[nb] and not reachable[nb]:
                    reachable[nb] = True
                    q.append(nb)

        head_only_idx: list[int] = []
        for vi, wp in enumerate(world_pts):
            if not reachable[vi]:
                head_only_idx.append(vi)
                continue
            w_lat = 1.0 - _smoothstep(max_x_jaw * 0.66, max_x_jaw, abs(wp.x))
            w_back = 1.0 - _smoothstep(y_corner - r_blend * 0.42, y_max_jaw, wp.y)
            w_throat = _smoothstep(z_throat_min, z_throat_min + max(0.06, float(head_frame["head_height"]) * 0.16), wp.z)
            if wp.y < y_corner - r_blend * 0.42 and abs(wp.x) < max_x_jaw * 0.70 and wp.z > z_throat_min + 0.05:
                w_jaw = 1.0
            else:
                w_jaw = max(0.0, min(1.0, w_lat * w_back * w_throat))
            if w_jaw <= 1e-4:
                head_only_idx.append(vi)
            else:
                vg_jaw.add([vi], w_jaw, "REPLACE")
                if w_jaw < 0.9999:
                    vg_head.add([vi], 1.0 - w_jaw, "REPLACE")
        if head_only_idx:
            vg_head.add(head_only_idx, 1.0, "REPLACE")

        # Post-skinning lip kiss-contact: NOW that upper lip (Head=1.0) and lower lip (Jaw=1.0)
        # are cleanly separated in vertex groups, tuck the tiny 1.2mm neutral cut gap shut visually!
        y_tip_kiss = float(seam_pts[0][0]) if seam_pts else -1.0
        for v in base_obj.data.vertices:
            wp = world_pts[v.index]
            if not ((y_tip_kiss - 0.014) <= wp.y <= (y_corner - 0.004)):
                continue
            if abs(wp.x) > max_x_jaw:
                continue
            zs = _eval_seam_z(seam_pts, min(wp.y, y_corner))
            dz = wp.z - zs
            if 0.00015 < abs(dz) <= 0.0022:
                v.co.z = zs + math.copysign(0.00012, dz)
        base_obj.data.update()
    else:
        vg_head.add(list(range(len(base_obj.data.vertices))), 1.0, "REPLACE")

    arm_mod = base_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj

    # Bind sub-meshes
    rigid_map = {
        "Eye_L": "Eye_L",
        "Eye_R": "Eye_R",
        "Eyelid_Upper_L": "Eyelid_Upper_L",
        "Eyelid_Lower_L": "Eyelid_Lower_L",
        "Eyelid_Upper_R": "Eyelid_Upper_R",
        "Eyelid_Lower_R": "Eyelid_Lower_R",
        "Gums_Upper": "Head",
        "Teeth_Upper": "Head",
        "Gums_Lower": "Jaw" if jaw_enabled else "Head",
        "Teeth_Lower": "Jaw" if jaw_enabled else "Head",
    }
    for sname, sobj in sub_objs.items():
        if sname in rigid_map:
            _bind_rigid_obj(sobj, rigid_map[sname])
        elif sname.startswith("Cheek_Inner_") and jaw_enabled:
            # Smoothly stretch inner cheek from upper palate (Head=1.0) to lower mandible (Jaw=1.0)
            sobj.parent = arm_obj
            sobj.vertex_groups.clear()
            vh = sobj.vertex_groups.new(name="Head")
            vj = sobj.vertex_groups.new(name="Jaw")
            zs = [v.co.z for v in sobj.data.vertices]
            z_lo, z_hi = min(zs), max(zs)
            z_span = max(1e-5, z_hi - z_lo)
            for v in sobj.data.vertices:
                tv = (v.co.z - z_lo) / z_span  # 0 = lower mandible, 1 = upper palate
                w_h = _smoothstep(0.12, 0.88, tv)
                w_j = 1.0 - w_h
                if w_h > 1e-4:
                    vh.add([v.index], w_h, "REPLACE")
                if w_j > 1e-4:
                    vj.add([v.index], w_j, "REPLACE")
            mod_ck = sobj.modifiers.new(name="Armature", type="ARMATURE")
            mod_ck.object = arm_obj
        elif sname == "Tongue" and "Tongue_Base" in arm_obj.pose.bones:
            sobj.parent = arm_obj
            sobj.vertex_groups.clear()
            vb = sobj.vertex_groups.new(name="Tongue_Base")
            vm = sobj.vertex_groups.new(name="Tongue_Mid")
            vt = sobj.vertex_groups.new(name="Tongue_Tip")
            tg_ys = [v.co.y for v in sobj.data.vertices]
            y_hi, y_lo = max(tg_ys), min(tg_ys)
            for v in sobj.data.vertices:
                s = (y_hi - v.co.y) / max(1e-6, y_hi - y_lo)
                wb = max(0.0, 1.0 - _smoothstep(0.18, 0.52, s))
                wt = _smoothstep(0.48, 0.85, s)
                wm = max(0.0, 1.0 - wb - wt)
                tot = max(1e-6, wb + wm + wt)
                if wb > 1e-4:
                    vb.add([v.index], wb / tot, "REPLACE")
                if wm > 1e-4:
                    vm.add([v.index], wm / tot, "REPLACE")
                if wt > 1e-4:
                    vt.add([v.index], wt / tot, "REPLACE")
            mod_tg = sobj.modifiers.new(name="Armature", type="ARMATURE")
            mod_tg.object = arm_obj

    # Also verify exact front-pole coverage of upper eyelid (preventing over-rotation exposing top of eyeball)
    # Since el_back = 156 deg, a clean downward blink of 52-64 deg leaves back edge tucked safely behind brow!
    if "Eyelid_Upper_L" in sub_objs:
        rot_signs["lid_pitch_down"] = _test_upper_lid_close_sign("Eyelid_Upper_L")
    return arm_obj, bone_names, rot_signs


def _reset_pose(arm_obj: bpy.types.Object) -> None:
    for pb in arm_obj.pose.bones:
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        pb.location = Vector((0.0, 0.0, 0.0))


def _create_facial_actions(
    arm_obj: bpy.types.Object,
    plan_dict: dict[str, Any],
    rot_signs: dict[str, float],
) -> list[str]:
    """Create 11 named, glTF/Godot-exportable facial movement Actions using Blender 5.2 Action Slots."""
    eye_spec = plan_dict["eye_spec"]
    jaw_spec = plan_dict.get("jaw_spec") or {}
    jaw_enabled = bool(jaw_spec.get("enabled", False)) and "Jaw" in arm_obj.pose.bones
    has_tongue = "Tongue_Base" in arm_obj.pose.bones

    gaze_yaw = math.radians(float(eye_spec.get("gaze_max_yaw_deg", 22.0)))
    gaze_pitch = math.radians(float(eye_spec.get("gaze_max_pitch_deg", 15.0)))
    blink_up = math.radians(float(eye_spec.get("blink_upper_deg", 46.0)))
    blink_lo = math.radians(float(eye_spec.get("blink_lower_deg", 18.0)))
    jaw_part = math.radians(float(jaw_spec.get("jaw_open_partial_deg", 18.0)))
    jaw_roar = math.radians(float(jaw_spec.get("jaw_open_roar_deg", 36.0)))

    s_ep = rot_signs["eye_pitch_down"]
    s_ey = rot_signs["eye_yaw_left"]
    s_lp = rot_signs["lid_pitch_down"]
    s_jw = rot_signs.get("jaw_open_down", -1.0)
    s_tp = rot_signs.get("tongue_pitch_down", -1.0)
    s_ty = rot_signs.get("tongue_yaw_left", 1.0)

    def _pose_dict(
        *,
        ey_l: float = 0.0, ep: float = 0.0,
        lid_frac: float = 0.0, jaw_rad: float = 0.0,
        tg_p: float = 0.0, tg_y: float = 0.0,
    ) -> dict[str, tuple[float, float, float]]:
        d: dict[str, tuple[float, float, float]] = {
            "Eye_L": (s_ep * ep, 0.0, s_ey * ey_l),
            "Eye_R": (s_ep * ep, 0.0, s_ey * ey_l),
            "Eyelid_Upper_L": (s_lp * blink_up * lid_frac, 0.0, 0.0),
            "Eyelid_Upper_R": (s_lp * blink_up * lid_frac, 0.0, 0.0),
            "Eyelid_Lower_L": (-s_lp * blink_lo * lid_frac, 0.0, 0.0),
            "Eyelid_Lower_R": (-s_lp * blink_lo * lid_frac, 0.0, 0.0),
        }
        if jaw_enabled:
            d["Jaw"] = (s_jw * jaw_rad, 0.0, 0.0)
        if has_tongue:
            d["Tongue_Base"] = (s_tp * tg_p * 0.45, 0.0, s_ty * tg_y * 0.45)
            d["Tongue_Mid"] = (s_tp * tg_p * 0.65, 0.0, s_ty * tg_y * 0.75)
            d["Tongue_Tip"] = (s_tp * tg_p * 0.85, 0.0, s_ty * tg_y * 0.90)
        return d

    clips: list[tuple[str, list[tuple[int, dict[str, tuple[float, float, float]]]]]] = [
        ("00_Neutral", [(1, _pose_dict()), (15, _pose_dict())]),
        ("01_Gaze_Left", [(1, _pose_dict(ey_l=gaze_yaw)), (15, _pose_dict(ey_l=gaze_yaw))]),
        ("02_Gaze_Right", [(1, _pose_dict(ey_l=-gaze_yaw)), (15, _pose_dict(ey_l=-gaze_yaw))]),
        ("03_Gaze_Up", [(1, _pose_dict(ep=-gaze_pitch)), (15, _pose_dict(ep=-gaze_pitch))]),
        ("04_Gaze_Down", [(1, _pose_dict(ep=gaze_pitch)), (15, _pose_dict(ep=gaze_pitch))]),
        ("05_Blink_Partial", [(1, _pose_dict(lid_frac=0.52)), (15, _pose_dict(lid_frac=0.52))]),
        ("06_Blink_Full", [(1, _pose_dict(lid_frac=1.02)), (15, _pose_dict(lid_frac=1.02))]),
    ]
    if jaw_enabled:
        clips.extend([
            ("07_Mouth_Partial", [(1, _pose_dict(jaw_rad=jaw_part)), (15, _pose_dict(jaw_rad=jaw_part))]),
            ("08_Mouth_Roar", [(1, _pose_dict(jaw_rad=jaw_roar, lid_frac=0.14)), (15, _pose_dict(jaw_rad=jaw_roar, lid_frac=0.14))]),
        ])
    if jaw_enabled and has_tongue:
        clips.append((
            "09_Tongue_Move",
            [
                (1, _pose_dict(jaw_rad=jaw_roar * 0.85, tg_p=-0.22, tg_y=0.34)),
                (15, _pose_dict(jaw_rad=jaw_roar * 0.85, tg_p=-0.22, tg_y=0.34)),
            ],
        ))

    # 10_Combined_Demo: smooth 240-frame @ 30fps (8.0s) full demonstration loop!
    demo_keys: list[tuple[int, dict[str, tuple[float, float, float]]]] = [
        (1, _pose_dict()),
        (20, _pose_dict(ey_l=gaze_yaw)),
        (42, _pose_dict(ey_l=-gaze_yaw)),
        (60, _pose_dict(ep=-gaze_pitch)),
        (78, _pose_dict(ep=gaze_pitch)),
        (94, _pose_dict()),
        (104, _pose_dict(lid_frac=1.02)),
        (114, _pose_dict()),
    ]
    if jaw_enabled:
        demo_keys.extend([
            (136, _pose_dict(jaw_rad=jaw_part, ey_l=gaze_yaw * 0.25)),
            (162, _pose_dict(jaw_rad=jaw_roar, lid_frac=0.12)),
        ])
        if has_tongue:
            demo_keys.extend([
                (180, _pose_dict(jaw_rad=jaw_roar * 0.88, tg_p=-0.24, tg_y=0.35)),
                (198, _pose_dict(jaw_rad=jaw_roar * 0.88, tg_p=0.14, tg_y=-0.35)),
            ])
        demo_keys.extend([
            (220, _pose_dict(jaw_rad=0.0, lid_frac=0.52)),
            (240, _pose_dict()),
        ])
    else:
        demo_keys.extend([(150, _pose_dict(lid_frac=0.52)), (180, _pose_dict())])
    clips.append(("10_Combined_Demo", demo_keys))

    arm_obj.animation_data_create()
    action_names: list[str] = []
    for act_name, keys in clips:
        act = bpy.data.actions.new(name=act_name)
        act.use_fake_user = True
        arm_obj.animation_data.action = act
        _reset_pose(arm_obj)
        for frame, pdict in keys:
            for bname, rot_xyz in pdict.items():
                pb = arm_obj.pose.bones.get(bname)
                if pb is not None:
                    pb.rotation_euler = Euler(rot_xyz, "XYZ")
                    pb.keyframe_insert(data_path="rotation_euler", frame=int(frame))
        # Stash on NLA track so glTF exporter reliably includes EVERY clip cleanly!
        trk = arm_obj.animation_data.nla_tracks.new()
        trk.name = act_name
        strip = trk.strips.new(act_name, 1, act)
        strip.name = act_name
        trk.mute = True
        action_names.append(act_name)

    # Leave neutral active
    arm_obj.animation_data.action = bpy.data.actions["00_Neutral"]
    bpy.context.scene.frame_set(1)
    bpy.context.scene.render.fps = 30
    return action_names


def _verify_movement_self_checks(
    arm_obj: bpy.types.Object,
    base_obj: bpy.types.Object,
    sub_objs: dict[str, bpy.types.Object],
    plan_dict: dict[str, Any],
) -> dict[str, Any]:
    """Run quantitative Blender-evaluated pose verification (teeth containment, jaw motion, blink)."""
    deps = bpy.context.evaluated_depsgraph_get()
    checks: dict[str, Any] = {}

    def _eval_world_verts(o: bpy.types.Object) -> list[Vector]:
        oe = o.evaluated_get(deps)
        me = oe.to_mesh()
        try:
            return [oe.matrix_world @ v.co for v in me.vertices]
        finally:
            oe.to_mesh_clear()

    # 1. Neutral rest teeth/tongue containment check
    arm_obj.animation_data.action = bpy.data.actions["00_Neutral"]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    deps.update()
    base_rest = _eval_world_verts(base_obj)
    b_front_y = min(p.y for p in base_rest)
    b_min_z = min(p.z for p in base_rest)
    # Build face-zone AABB at snout to test teeth poke-through
    jaw_spec = plan_dict.get("jaw_spec") or {}
    seam_pts = jaw_spec.get("mouth_seam_points_yz") or []
    y_corner = float(jaw_spec.get("mouth_corner_y", 0.0))
    int_poke = 0
    for nm in ("Teeth_Upper", "Teeth_Lower", "Tongue"):
        if nm in sub_objs:
            tv = _eval_world_verts(sub_objs[nm])
            # Count any vertex sticking forward past snout tip Y or dropping far below chin
            for p in tv:
                if p.y < b_front_y + 0.002:
                    int_poke += 1
    checks["closed_mouth_front_poke_verts"] = int_poke
    checks["closed_base_front_y"] = round(b_front_y, 5)
    checks["closed_base_min_z"] = round(b_min_z, 5)

    # 2. Full blink check (upper lid front rim moves downward vs neutral!)
    lid_u_rest = _eval_world_verts(sub_objs["Eyelid_Upper_L"])
    lid_u_min_z_rest = min(p.z for p in lid_u_rest)
    arm_obj.animation_data.action = bpy.data.actions["06_Blink_Full"]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    deps.update()
    lid_u_blink = _eval_world_verts(sub_objs["Eyelid_Upper_L"])
    lid_u_min_z_blink = min(p.z for p in lid_u_blink)
    checks["upper_lid_drop_on_full_blink_m"] = round(lid_u_min_z_rest - lid_u_min_z_blink, 5)

    # 3. Roar jaw movement check (protected body stays 0.000000, lower teeth follow jaw)
    if "08_Mouth_Roar" in bpy.data.actions and "Teeth_Lower" in sub_objs:
        arm_obj.animation_data.action = bpy.data.actions["00_Neutral"]
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        deps.update()
        tl_rest_z = sum(p.z for p in _eval_world_verts(sub_objs["Teeth_Lower"])) / max(1, len(sub_objs["Teeth_Lower"].data.vertices))
        tu_rest_z = sum(p.z for p in _eval_world_verts(sub_objs["Teeth_Upper"])) / max(1, len(sub_objs["Teeth_Upper"].data.vertices))
        base_rest_low = [p for p in base_rest if p.z < float(jaw_spec.get("throat_blend_z_min", -999.0)) - 0.05]

        arm_obj.animation_data.action = bpy.data.actions["08_Mouth_Roar"]
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        deps.update()
        tl_roar_z = sum(p.z for p in _eval_world_verts(sub_objs["Teeth_Lower"])) / max(1, len(sub_objs["Teeth_Lower"].data.vertices))
        tu_roar_z = sum(p.z for p in _eval_world_verts(sub_objs["Teeth_Upper"])) / max(1, len(sub_objs["Teeth_Upper"].data.vertices))
        base_roar = _eval_world_verts(base_obj)
        prot_disp = 0.0
        if base_rest_low:
            # Sample protected vertices strictly below jaw throat blend
            for v_i, p in enumerate(base_rest):
                if p.z < float(jaw_spec.get("throat_blend_z_min", -999.0)) - 0.05:
                    prot_disp = max(prot_disp, (base_roar[v_i] - p).length)
        checks["lower_teeth_drop_on_roar_m"] = round(tl_rest_z - tl_roar_z, 5)
        checks["upper_teeth_drift_on_roar_m"] = round(abs(tu_rest_z - tu_roar_z), 6)
        checks["protected_body_max_disp_on_roar_m"] = round(prot_disp, 6)

    # Restore neutral
    arm_obj.animation_data.action = bpy.data.actions["00_Neutral"]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    _ = seam_pts, y_corner
    return checks


def reconstruct_facial_anatomy(
    input_glb_path: str,
    plan_dict: dict[str, Any],
    eye_texture_paths: dict[str, str],
    output_blend_path: str,
    output_rigged_glb_path: str,
    *,
    base_skin_rgb: list[int] | None = None,
) -> dict[str, Any]:
    """Build functional orbital cavities, eyes/eyelids, curved mouth/jaw, internal anatomy & FacialRig."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    src = Path(input_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Base working GLB not found: {src}")

    geometry_ops.import_model(str(src), merge_vertices=True, import_shading="NORMALS")
    objs = geometry_ops.get_mesh_objects()
    if not objs:
        raise ValueError("No mesh object imported from working GLB.")
    base_obj = objs[0]
    base_obj.name = "Asset_Base_Skin"
    if len(objs) > 1:
        geometry_ops.deselect_all()
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = base_obj
        bpy.ops.object.join()

    geometry_ops.deselect_all()
    base_obj.select_set(True)
    bpy.context.view_layer.objects.active = base_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    geometry_ops.set_smooth_shading(base_obj)

    eye_spec = plan_dict["eye_spec"]
    jaw_spec = plan_dict.get("jaw_spec") or {}
    int_spec = plan_dict.get("internal_spec") or {}
    prot_boxes = _parse_boxes(plan_dict.get("protected_regions"))

    # Assign clean neutral/preview materials
    skin_rgb = base_skin_rgb or [132, 134, 138]
    mat_skin = _make_pbr_solid_material("Mat_Body_Head_Skin", skin_rgb, roughness=0.68)
    mat_socket = _make_pbr_solid_material("Mat_Eye_Socket_Interior", eye_spec.get("socket_interior_rgb", [18, 20, 24]), roughness=0.88)
    mat_lid = _make_pbr_solid_material("Mat_Eyelid_Skin", eye_spec.get("eyelid_base_rgb", [68, 82, 98]), roughness=0.64)
    mat_eye = _make_textured_pbr_material(
        "Mat_Eye_Iris",
        eye_texture_paths.get("base_color", ""),
        orm_path=eye_texture_paths.get("orm", ""),
        normal_path=eye_texture_paths.get("normal_tangent", ""),
        coat_weight=0.85,
        specular_ior=0.62,
    )
    mat_mouth = _make_pbr_solid_material("Mat_Mouth_Interior", jaw_spec.get("mouth_interior_rgb", [34, 14, 16]), roughness=0.62)
    mat_mouth.use_backface_culling = False
    mat_gums = _make_pbr_solid_material("Mat_Gums", int_spec.get("gum_rgb", [118, 48, 52]), roughness=0.38)
    mat_teeth = _make_pbr_solid_material("Mat_Teeth", int_spec.get("teeth_rgb", [218, 206, 178]), roughness=0.28, coat_weight=0.25)
    mat_tongue = _make_pbr_solid_material("Mat_Tongue", int_spec.get("tongue_rgb", [142, 54, 58]), roughness=0.34, coat_weight=0.20)

    base_obj.data.materials.clear()
    base_obj.data.materials.append(mat_skin)
    socket_mat_idx = len(base_obj.data.materials)
    base_obj.data.materials.append(mat_socket)

    # Phase A: Recess orbital cavities
    eye_stats = _recess_orbital_socket_on_obj(base_obj, eye_spec, prot_boxes, socket_mat_idx)

    # Phase B: Curved mouth separation, lip thickness, inner cheeks & oral cavity
    mouth_stats: dict[str, Any] = {"enabled": False}
    if bool(jaw_spec.get("enabled", False)):
        mouth_stats = _carve_curved_mouth_and_oral_cavity(base_obj, jaw_spec, mat_mouth)
        mouth_stats["enabled"] = True

    # Phase C & D: Movable eyeballs + thick concentric upper/lower eyelids
    r_eye = float(eye_spec["eyeball_radius"])
    sub_objs: dict[str, bpy.types.Object] = {}
    for suffix, key, sign in (("L", "left_center_bl", 1.0), ("R", "right_center_bl", -1.0)):
        ctr = eye_spec[key]
        sub_objs[f"Eye_{suffix}"] = _create_uv_eyeball(
            f"Eye_{suffix}",
            ctr,
            r_eye,
            float(eye_spec.get("gaze_yaw_outward_deg", 16.0)),
            float(eye_spec.get("gaze_pitch_deg", 0.0)),
            sign,
            mat_eye,
        )
        sub_objs[f"Eyelid_Upper_{suffix}"] = _create_concentric_eyelid(
            f"Eyelid_Upper_{suffix}",
            ctr,
            r_eye,
            float(eye_spec.get("eyelid_thickness_ratio", 0.085)),
            True,
            float(eye_spec.get("upper_eyelid_coverage", 0.24)),
            float(eye_spec.get("orbital_yaw_outward_deg", 28.0)),
            float(eye_spec.get("gaze_pitch_deg", 0.0)),
            float(eye_spec.get("lid_arch_skew_deg", 12.0)),
            sign,
            mat_lid,
            recess_inset_ratio=float(eye_spec.get("eyelid_recess_inset_ratio", 0.08)),
        )
        sub_objs[f"Eyelid_Lower_{suffix}"] = _create_concentric_eyelid(
            f"Eyelid_Lower_{suffix}",
            ctr,
            r_eye,
            float(eye_spec.get("eyelid_thickness_ratio", 0.085)),
            False,
            float(eye_spec.get("lower_eyelid_coverage", 0.20)),
            float(eye_spec.get("orbital_yaw_outward_deg", 28.0)),
            float(eye_spec.get("gaze_pitch_deg", 0.0)),
            float(eye_spec.get("lid_arch_skew_deg", 12.0)),
            sign,
            mat_lid,
            recess_inset_ratio=float(eye_spec.get("eyelid_recess_inset_ratio", 0.08)),
        )

    # Phase D2: Continuous inner-cheek buccal membranes closing side openings during jaw opening
    if bool(jaw_spec.get("enabled", False)) and bool(jaw_spec.get("inner_cheek_membrane_enabled", True)):
        mat_cheek = _make_pbr_solid_material("Mat_Buccal_Cheek", [34, 14, 16], roughness=0.62)
        mat_cheek.use_backface_culling = False
        cheek_objs = _build_buccal_cheek_folds(jaw_spec, mat_cheek)
        sub_objs.update(cheek_objs)
        mouth_stats["buccal_cheeks"] = list(cheek_objs.keys())

    # Phase E: Optional inferred internal anatomy
    if bool(jaw_spec.get("enabled", False)) and bool(int_spec.get("enabled", False)):
        internal_objs = _build_internal_anatomy(jaw_spec, int_spec, mat_gums, mat_teeth, mat_tongue)
        sub_objs.update(internal_objs)

    # Phase F: Armature, smooth skinning & 11 named animation Actions
    arm_obj, bone_names, rot_signs = _create_facial_armature_and_skin(base_obj, sub_objs, plan_dict)
    action_names = _create_facial_actions(arm_obj, plan_dict, rot_signs)
    movement_checks = _verify_movement_self_checks(arm_obj, base_obj, sub_objs, plan_dict)

    # Save editable .blend
    blend_p = Path(output_blend_path).resolve()
    blend_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))

    # Export rigged GLB (with skins + all Actions + materials!)
    glb_p = Path(output_rigged_glb_path).resolve()
    glb_p.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.deselect_all()
    arm_obj.select_set(True)
    base_obj.select_set(True)
    for so in sub_objs.values():
        so.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.export_scene.gltf(
        filepath=str(glb_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_skins=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_bake_animation=True,
        export_nla_strips=False,
    )

    return {
        "editable_blend": str(blend_p),
        "rigged_glb": str(glb_p),
        "base_vertices": len(base_obj.data.vertices),
        "base_faces": len(base_obj.data.polygons),
        "sub_objects": {k: len(v.data.polygons) for k, v in sub_objs.items()},
        "bones": bone_names,
        "actions": action_names,
        "rotation_signs": rot_signs,
        "eye_stats": eye_stats,
        "mouth_stats": mouth_stats,
        "movement_checks": movement_checks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def apply_transferred_textures_to_blend(
    blend_path: str,
    skin_albedo_path: str,
    skin_orm_path: str,
    skin_normal_path: str,
    output_blend_path: str,
    output_textured_glb_path: str,
    *,
    eyelid_rgb_override: list[int] | None = None,
) -> dict[str, Any]:
    """Attach transferred V5/R2 PBR textures to Asset_Base_Skin inside editable .blend and re-export GLB."""
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
    base_obj = bpy.data.objects.get("Asset_Base_Skin")
    arm_obj = bpy.data.objects.get("FacialRig")
    if base_obj is None or arm_obj is None:
        raise ValueError("Missing Asset_Base_Skin or FacialRig in blend file.")

    # Transfer UVs from the unwrapped proxy if the caller passed a pre-unwrapped GLB path separately
    mat_skin = _make_textured_pbr_material(
        "Mat_Body_Head_Skin",
        skin_albedo_path,
        orm_path=skin_orm_path,
        normal_path=skin_normal_path,
        normal_strength=0.85,
    )
    if base_obj.data.materials:
        base_obj.data.materials[0] = mat_skin
    else:
        base_obj.data.materials.append(mat_skin)

    # Use image-based procedural scaled eyelid texture when supplied (glTF/Godot exportable!),
    # otherwise fall back cleanly to procedural Voronoi node material for Blender renders.
    eyelid_bc = ""
    eyelid_orm = ""
    eyelid_nrm = ""
    if skin_albedo_path:
        cand_dir = Path(skin_albedo_path).resolve().parent.parent / "eye_textures"
        if (cand_dir / "eyelid_base_color.png").exists():
            eyelid_bc = str(cand_dir / "eyelid_base_color.png")
            eyelid_orm = str(cand_dir / "eyelid_orm.png")
            eyelid_nrm = str(cand_dir / "eyelid_normal.png")

    if eyelid_bc:
        mat_lid_final = _make_textured_pbr_material(
            "Mat_Eyelid_Skin",
            eyelid_bc,
            orm_path=eyelid_orm,
            normal_path=eyelid_nrm,
            normal_strength=0.9,
            roughness_fallback=0.58,
            specular_ior=0.42,
        )
    else:
        mat_lid_final = bpy.data.materials.get("Mat_Eyelid_Skin") or bpy.data.materials.new("Mat_Eyelid_Skin")
        nt_l = _ensure_node_tree(mat_lid_final)
        nt_l.nodes.clear()
        out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
        bsdf_l = nt_l.nodes.new("ShaderNodeBsdfPrincipled")
        nt_l.links.new(bsdf_l.outputs["BSDF"], out_l.inputs["Surface"])
        l_rgb = eyelid_rgb_override if eyelid_rgb_override is not None else [64, 78, 94]
        lin_base = tuple(_srgb_to_linear(max(0.0, min(1.0, float(c) / 255.0))) for c in l_rgb[:3])
        lin_dark = tuple(c * 0.58 for c in lin_base)
        tc = nt_l.nodes.new("ShaderNodeTexCoord")
        vor = nt_l.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "F1"
        vor.inputs["Scale"].default_value = 34.0
        vor.inputs["Randomness"].default_value = 0.72
        nt_l.links.new(tc.outputs["UV"], vor.inputs["Vector"])
        mix_c = nt_l.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.inputs[6].default_value = (lin_dark[0], lin_dark[1], lin_dark[2], 1.0)
        mix_c.inputs[7].default_value = (lin_base[0], lin_base[1], lin_base[2], 1.0)
        nt_l.links.new(vor.outputs["Distance"], mix_c.inputs[0])
        nt_l.links.new(mix_c.outputs[2], bsdf_l.inputs["Base Color"])
        bsdf_l.inputs["Roughness"].default_value = 0.58
        if "Specular IOR Level" in bsdf_l.inputs:
            bsdf_l.inputs["Specular IOR Level"].default_value = 0.42
        bump = nt_l.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.28
        bump.inputs["Distance"].default_value = 0.0025
        nt_l.links.new(vor.outputs["Distance"], bump.inputs["Height"])
        nt_l.links.new(bump.outputs["Normal"], bsdf_l.inputs["Normal"])

    for lid_name in ("Eyelid_Upper_L", "Eyelid_Lower_L", "Eyelid_Upper_R", "Eyelid_Lower_R"):
        lid_obj = bpy.data.objects.get(lid_name)
        if lid_obj is not None and lid_obj.type == "MESH":
            lid_obj.data.materials.clear()
            lid_obj.data.materials.append(mat_lid_final)

    out_b = Path(output_blend_path).resolve()
    out_b.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_b))

    out_g = Path(output_textured_glb_path).resolve()
    out_g.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.deselect_all()
    for o in bpy.context.scene.objects:
        if o.type in ("ARMATURE", "MESH"):
            o.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.export_scene.gltf(
        filepath=str(out_g),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_skins=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_bake_animation=True,
        export_nla_strips=False,
    )
    return {"editable_blend": str(out_b), "rigged_textured_glb": str(out_g), "size_bytes": int(out_g.stat().st_size)}


def bake_v5_textures_onto_r3b_skin(
    blend_path: str,
    v5_source_glb: str,
    highres_repaired_glb: str,
    output_dir: str,
    *,
    uv_skin_glb_path: str = "",
    resolution: int = 2048,
    padding_px: int = 8,
) -> dict[str, Any]:
    """Bake V5 albedo/ORM + repaired R2 tangent normal/AO onto the R3-B skin mesh UV atlas."""
    t0 = time.perf_counter()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
    base_obj = bpy.data.objects.get("Asset_Base_Skin")
    if base_obj is None:
        raise ValueError("Asset_Base_Skin not found in blend file.")

    # Export clean unrigged neutral base skin for xatlas or Smart UV unwrap if needed
    if uv_skin_glb_path and Path(uv_skin_glb_path).exists():
        # Copy UV layer from external xatlas-unwrapped GLB by matching vertex count (same order!)
        pre_objs = set(o.name for o in bpy.data.objects)
        geometry_ops.import_model(str(Path(uv_skin_glb_path).resolve()), merge_vertices=False, import_shading="NORMALS")
        imp = [o for o in bpy.data.objects if o.name not in pre_objs and o.type == "MESH"]
        if imp and imp[0].data.uv_layers:
            # Transfer via DATA_TRANSFER modifier (nearest face corner, safe even if split vertices differ!)
            src_uv_obj = imp[0]
            if not base_obj.data.uv_layers:
                base_obj.data.uv_layers.new(name="UVMap")
            dt = base_obj.modifiers.new(name="CopyUV", type="DATA_TRANSFER")
            dt.object = src_uv_obj
            dt.use_loop_data = True
            dt.data_types_loops = {"UV"}
            dt.loop_mapping = "POLYINTERP_NEAREST"
            geometry_ops.deselect_all()
            base_obj.select_set(True)
            bpy.context.view_layer.objects.active = base_obj
            bpy.ops.object.modifier_apply(modifier=dt.name)
            for io in imp:
                bpy.data.objects.remove(io, do_unlink=True)
    else:
        # Fast built-in Blender Smart UV unwrap on base_obj
        if not base_obj.data.uv_layers:
            base_obj.data.uv_layers.new(name="UVMap")
        geometry_ops.deselect_all()
        base_obj.select_set(True)
        bpy.context.view_layer.objects.active = base_obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=float(padding_px) / float(resolution))
        bpy.ops.uv.pack_islands(margin=float(padding_px) / float(resolution))
        bpy.ops.object.mode_set(mode="OBJECT")

    # Save UV-updated blend right away before baking
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(blend_path).resolve()))

    # Isolate base_obj as a temporary clean duplicate for selected-to-active Cycles baking
    dup = base_obj.copy()
    dup.data = base_obj.data.copy()
    dup.modifiers.clear()
    dup.parent = None
    dup.matrix_world = base_obj.matrix_world.copy()
    bpy.context.scene.collection.objects.link(dup)

    # Export neutral UV'd skin GLB for pure-NumPy UV->world-pos eye erasure later!
    uv_export_glb = out_root / "r3b_skin_uv.glb"
    geometry_ops.deselect_all()
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    bpy.ops.export_scene.gltf(
        filepath=str(uv_export_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_skins=False,
        export_animations=False,
    )

    # Set up Cycles CUDA (fallback CPU)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0
    device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        any_gpu = False
        for d in prefs.devices:
            d.use = (d.type == "CUDA")
            any_gpu = any_gpu or d.use
        if any_gpu:
            scene.cycles.device = "GPU"
            device = "CUDA"
    except Exception:
        scene.cycles.device = "CPU"
        device = "CPU"

    # Hide all scene objects except bake pair
    for o in bpy.data.objects:
        o.hide_render = (o != dup)

    def _new_img(nm: str, non_color: bool = False) -> bpy.types.Image:
        img = bpy.data.images.new(nm, width=resolution, height=resolution, alpha=False, float_buffer=False)
        img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        return img

    def _bind_active_img(mat: bpy.types.Material, img: bpy.types.Image) -> None:
        nt = _ensure_node_tree(mat)
        for n in nt.nodes:
            n.select = False
        tn = nt.nodes.get("_BakeTarget") or nt.nodes.new("ShaderNodeTexImage")
        tn.name = "_BakeTarget"
        tn.image = img
        tn.select = True
        nt.nodes.active = tn

    work_mat = bpy.data.materials.new("_R3B_WorkBake")
    _ensure_node_tree(work_mat)
    # Assign work_mat across all slots on dup so every island receives baked colors cleanly
    if not dup.data.materials:
        dup.data.materials.append(work_mat)
    else:
        for i in range(len(dup.data.materials)):
            dup.data.materials[i] = work_mat

    # Remove any minimal glTF Material Output stub created earlier so Blender 5.2's importer
    # recreates its full socket schema (incl. Iridescence Factor) without KeyError.
    old_gltf_ng = bpy.data.node_groups.get("glTF Material Output")
    if old_gltf_ng is not None and not any(s.name == "Iridescence Factor" for s in getattr(old_gltf_ng.interface, "items_tree", ())):
        # Recreate only when exporting later if needed
        bpy.data.node_groups.remove(old_gltf_ng, do_unlink=True)

    # 1. Import V5 textured GLB and bake Base Color + ORM via EMIT
    pre_v5 = set(o.name for o in bpy.data.objects)
    geometry_ops.import_model(str(Path(v5_source_glb).resolve()), merge_vertices=False, import_shading="NORMALS")
    v5_objs = [o for o in bpy.data.objects if o.name not in pre_v5 and o.type == "MESH"]
    v5_src = v5_objs[0]
    v5_src.hide_render = False
    v5_mat = v5_src.data.materials[0] if v5_src.data.materials else None

    def _find_tex_node(mat: bpy.types.Material | None, socket_name: str) -> bpy.types.Image | None:
        if mat is None or not getattr(mat, "node_tree", None):
            return None
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or socket_name not in bsdf.inputs or not bsdf.inputs[socket_name].is_linked:
            return None
        cur = bsdf.inputs[socket_name].links[0].from_node
        if cur.type == "TEX_IMAGE" and cur.image:
            return cur.image
        if cur.type == "SEPARATE_COLOR" and cur.inputs["Color"].is_linked:
            fn = cur.inputs["Color"].links[0].from_node
            if fn.type == "TEX_IMAGE" and fn.image:
                return fn.image
        return None

    v5_bc_img = _find_tex_node(v5_mat, "Base Color")
    v5_orm_img = _find_tex_node(v5_mat, "Roughness")

    def _make_emit_tex(name: str, src_img: bpy.types.Image, non_color: bool = False) -> bpy.types.Material:
        m = bpy.data.materials.new(name)
        nt = _ensure_node_tree(m)
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        tn = nt.nodes.new("ShaderNodeTexImage")
        src_img.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        tn.image = src_img
        nt.links.new(tn.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    albedo_out = out_root / "r3b_skin_albedo_raw.png"
    orm_out = out_root / "r3b_skin_orm.png"
    nrm_out = out_root / "r3b_skin_normal.png"

    scene.cycles.samples = 1
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.035
    scene.render.bake.max_ray_distance = 0.09
    scene.render.bake.use_clear = True
    scene.render.bake.margin = int(padding_px)

    if v5_bc_img is not None:
        v5_src.data.materials[0] = _make_emit_tex("_V5EmitBC", v5_bc_img, non_color=False)
        img_bc = _new_img("r3b_bc", non_color=False)
        _bind_active_img(work_mat, img_bc)
        geometry_ops.deselect_all()
        v5_src.select_set(True)
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        bpy.ops.object.bake(type="EMIT")
        img_bc.filepath_raw = str(albedo_out)
        img_bc.file_format = "PNG"
        img_bc.save()

    if v5_orm_img is not None:
        v5_src.data.materials[0] = _make_emit_tex("_V5EmitORM", v5_orm_img, non_color=True)
        img_orm = _new_img("r3b_orm", non_color=True)
        _bind_active_img(work_mat, img_orm)
        geometry_ops.deselect_all()
        v5_src.select_set(True)
        dup.select_set(True)
        bpy.context.view_layer.objects.active = dup
        bpy.ops.object.bake(type="EMIT")
        img_orm.filepath_raw = str(orm_out)
        img_orm.file_format = "PNG"
        img_orm.save()

    for o in v5_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    # 2. Bake fresh tangent-space Normal from high-res repaired R2 master!
    pre_hi = set(o.name for o in bpy.data.objects)
    geometry_ops.import_model(str(Path(highres_repaired_glb).resolve()), merge_vertices=True, import_shading="NORMALS")
    hi_objs = [o for o in bpy.data.objects if o.name not in pre_hi and o.type == "MESH"]
    hi_src = hi_objs[0]
    geometry_ops.set_smooth_shading(hi_src)
    hi_src.hide_render = False
    scene.render.bake.cage_extrusion = 0.025
    scene.render.bake.max_ray_distance = 0.075
    scene.render.bake.normal_space = "TANGENT"
    img_nrm = _new_img("r3b_nrm", non_color=True)
    _bind_active_img(work_mat, img_nrm)
    geometry_ops.deselect_all()
    hi_src.select_set(True)
    dup.select_set(True)
    bpy.context.view_layer.objects.active = dup
    bpy.ops.object.bake(type="NORMAL")
    img_nrm.filepath_raw = str(nrm_out)
    img_nrm.file_format = "PNG"
    img_nrm.save()

    for o in hi_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.objects.remove(dup, do_unlink=True)

    return {
        "uv_skin_glb": str(uv_export_glb),
        "albedo_raw_png": str(albedo_out),
        "orm_png": str(orm_out),
        "normal_png": str(nrm_out),
        "device_used": device,
        "resolution": resolution,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def render_facial_anatomy_poses(
    blend_path: str,
    output_dir: str,
    shots: list[dict[str, Any]],
    *,
    resolution: int = 768,
    clay_mode_override_rgb: list[int] | None = None,
) -> dict[str, Any]:
    """Render consistent multi-angle neutral-clay, material-preview, and wireframe pose shots.

    Each shot dict: `{name, action, frame, target, camera_pos, shader_mode, lens_mm}`.
    """
    t0 = time.perf_counter()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    if not scene.world:
        scene.world = bpy.data.worlds.new("StudioWorld")
    wnt = _ensure_node_tree(scene.world)
    bg = next((n for n in wnt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.045, 0.050, 0.060, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # Remove old lights/cameras and build crisp 4-light studio rig (consistent across all shots!)
    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    def _add_sun(nm: str, rot_deg: tuple[float, float, float], energy: float, color: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = math.radians(14.0)
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
        scene.collection.objects.link(lo)

    _add_sun("Key", (54.0, 0.0, 32.0), 2.8, (1.0, 0.98, 0.95))
    _add_sun("Fill", (62.0, 0.0, -48.0), 1.35, (0.88, 0.93, 1.0))
    _add_sun("Rim", (48.0, 0.0, 158.0), 1.55, (0.98, 0.99, 1.0))
    _add_sun("BottomBounce", (145.0, 0.0, 0.0), 0.72, (0.95, 0.95, 0.98))

    cd = bpy.data.cameras.new("PoseCam")
    cam = bpy.data.objects.new("PoseCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    arm_obj = bpy.data.objects.get("FacialRig")
    mesh_objs = [o for o in scene.objects if o.type == "MESH"]
    # Save original material lists so clay/material/wire switches cleanly
    orig_mats = {o.name: list(o.data.materials) for o in mesh_objs}
    orig_mat_idx = {o.name: [p.material_index for p in o.data.polygons] for o in mesh_objs}

    clay_rgb = clay_mode_override_rgb or [152, 150, 146]
    mat_clay = _make_pbr_solid_material("_PoseClay", clay_rgb, roughness=0.68)
    mat_clay_dark = _make_pbr_solid_material("_PoseClayDark", [48, 50, 54], roughness=0.78)
    mat_clay_eye = _make_pbr_solid_material("_PoseClayEye", [190, 186, 178], roughness=0.22, coat_weight=0.55)
    mat_clay_lid = _make_pbr_solid_material("_PoseClayLid", [134, 132, 128], roughness=0.70)
    mat_clay_teeth = _make_pbr_solid_material("_PoseClayTeeth", [198, 192, 182], roughness=0.35)

    def _apply_mode(mode: str) -> None:
        # Remove temporary wireframe modifiers
        for o in mesh_objs:
            wm = o.modifiers.get("_PoseWire")
            if wm is not None:
                o.modifiers.remove(wm)
        if mode == "material":
            for o in mesh_objs:
                o.data.materials.clear()
                for m in orig_mats[o.name]:
                    o.data.materials.append(m)
                for p, mi in zip(o.data.polygons, orig_mat_idx[o.name]):
                    p.material_index = mi
        else:
            for o in mesh_objs:
                o.data.materials.clear()
                if o.name.startswith("Eye_"):
                    o.data.materials.append(mat_clay_eye)
                elif o.name.startswith("Eyelid_"):
                    o.data.materials.append(mat_clay_lid)
                elif o.name.startswith("Teeth_"):
                    o.data.materials.append(mat_clay_teeth)
                elif o.name in ("Gums_Upper", "Gums_Lower", "Tongue"):
                    o.data.materials.append(mat_clay_dark)
                else:
                    o.data.materials.append(mat_clay)
                    o.data.materials.append(mat_clay_dark)
                    # Keep interior socket/mouth dark in clay mode for readability!
                    for p, mi in zip(o.data.polygons, orig_mat_idx[o.name]):
                        p.material_index = 1 if mi > 0 else 0
            if mode == "wireframe":
                mat_wire = bpy.data.materials.get("_PoseWireMat") or _make_pbr_solid_material("_PoseWireMat", [28, 34, 42], roughness=0.9)
                for o in mesh_objs:
                    if not o.name.startswith("Eye_"):
                        o.data.materials.append(mat_wire)
                        wm = o.modifiers.new(name="_PoseWire", type="WIREFRAME")
                        wm.thickness = 0.00085 if o.name == "Asset_Base_Skin" else 0.0006
                        wm.use_replace = False
                        wm.material_offset = len(o.data.materials) - 1

    rendered: dict[str, str] = {}
    for sh in shots:
        nm = str(sh["name"])
        act_name = str(sh.get("action", "00_Neutral"))
        frame = int(sh.get("frame", 1))
        mode = str(sh.get("shader_mode", "clay"))
        tgt = Vector(tuple(float(x) for x in sh["target"]))
        cpos = Vector(tuple(float(x) for x in sh["camera_pos"]))
        lens = float(sh.get("lens_mm", 55.0))
        if arm_obj is not None and arm_obj.animation_data is not None and act_name in bpy.data.actions:
            arm_obj.animation_data.action = bpy.data.actions[act_name]
            scene.frame_set(frame)
            bpy.context.view_layer.update()
        _apply_mode(mode)
        cam.location = cpos
        direction = (tgt - cpos).normalized()
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cd.lens = lens
        cd.clip_start = 0.01
        cd.clip_end = 100.0
        out_png = out_root / f"{nm}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered[nm] = str(out_png)

    return {"rendered": rendered, "count": len(rendered), "elapsed_seconds": round(time.perf_counter() - t0, 2)}
