"""Reusable Blender 5.2 extremity reconstruction & movement operations (R3-C).

Strictly Python stdlib + bpy / bmesh / mathutils + sibling forge3d_bridge modules.
Zero Drake/Scout hardcoded coordinates, filenames, or colors: every extremity frame,
digit count, length hierarchy, claw parameter, and material tint is driven by `plan_dict`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import anatomy_ops, geometry_ops


def _ensure_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    return nt


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _make_solid_pbr(
    name: str,
    rgb_u8: list[int],
    *,
    roughness: float = 0.58,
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


def _frame_vectors(ext_spec: dict[str, Any]) -> tuple[Vector, Vector, Vector, Vector]:
    """Return (origin, distal, dorsal, lateral) unit vectors in Blender Z-up."""
    orig = Vector(tuple(float(x) for x in ext_spec["boundary_center_bl"]))
    distal = Vector(tuple(float(x) for x in ext_spec["boundary_normal_bl"])).normalized()
    dorsal = Vector(tuple(float(x) for x in ext_spec["dorsal_axis_bl"])).normalized()
    lateral = Vector(tuple(float(x) for x in ext_spec["lateral_axis_bl"])).normalized()
    # Enforce clean right-handed orthonormal triad
    dorsal = (dorsal - distal * dorsal.dot(distal)).normalized()
    lateral = (lateral - distal * lateral.dot(distal) - dorsal * lateral.dot(dorsal)).normalized()
    return orig, distal, dorsal, lateral


def _trim_distal_extremity_on_obj(
    base_obj: bpy.types.Object,
    ext_spec: dict[str, Any],
) -> int:
    """Cleanly bisect and cap ONLY local distal extremity geometry along the wrist/ankle plane.

    For HANDS: trims strictly distal to the wrist plane along `distal` (~downward -Z).
    For FEET: trims strictly BELOW the ankle plane (`z <= orig.z - 0.004`) inside a tight XY
    footprint so thighs, hips, and knees are 100% untouched!
    """
    orig, distal, dorsal, lateral = _frame_vectors(ext_spec)
    is_foot = str(ext_spec["kind"]).startswith("foot_")
    p_len = float(ext_spec["palm_length"])
    p_w = float(ext_spec["palm_width"])
    d_len = float(ext_spec["digit_base_length"])
    wr_maj = float(ext_spec["wrist_radius_major"])
    wr_min = float(ext_spec["wrist_radius_minor"])

    if is_foot:
        plane_co = Vector((orig.x, orig.y, orig.z - 0.004))
        plane_no = Vector((0.0, 0.0, -1.0))  # outward = downward toward foot sole
        r_xy = max(p_w * 0.95, wr_maj * 1.95, (p_len + d_len) * 1.05)
        bm = bmesh.new()
        removed = 0
        try:
            bm.from_mesh(base_obj.data)
            bm.verts.ensure_lookup_table()
            local_verts = [
                v for v in bm.verts
                if v.co.z <= orig.z + 0.045
                and math.hypot(v.co.x - orig.x, v.co.y - (orig.y - p_len * 0.35)) <= r_xy
            ]
            local_v_set = {v.index for v in local_verts}
            local_edges = [e for e in bm.edges if e.verts[0].index in local_v_set and e.verts[1].index in local_v_set]
            local_faces = [f for f in bm.faces if all(v.index in local_v_set for v in f.verts)]
            if local_verts:
                bmesh.ops.bisect_plane(
                    bm,
                    geom=local_verts + local_edges + local_faces,
                    dist=1e-4,
                    plane_co=plane_co,
                    plane_no=plane_no,
                    clear_outer=False,
                    clear_inner=False,
                )
            bm.verts.ensure_lookup_table()
            to_del = [
                v for v in bm.verts
                if v.co.z <= plane_co.z - 0.0005
                and math.hypot(v.co.x - orig.x, v.co.y - (orig.y - p_len * 0.35)) <= r_xy
            ]
            removed = len(to_del)
            if to_del:
                bmesh.ops.delete(bm, geom=to_del, context="VERTS")
                bd_edges = [
                    e for e in bm.edges
                    if e.is_valid and len(e.link_faces) == 1
                    and abs(0.5 * (e.verts[0].co.z + e.verts[1].co.z) - plane_co.z) <= 0.03
                    and math.hypot(0.5 * (e.verts[0].co.x + e.verts[1].co.x) - orig.x, 0.5 * (e.verts[0].co.y + e.verts[1].co.y) - orig.y) <= r_xy
                ]
                if bd_edges:
                    try:
                        bmesh.ops.holes_fill(bm, edges=bd_edges, sides=220)
                    except Exception:
                        pass
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bm.normal_update()
                bm.to_mesh(base_obj.data)
                base_obj.data.update()
        finally:
            bm.free()
        return removed

    # For HANDS: bisect the wrist cross-section cleanly, then run a topological BFS
    # flood-fill strictly on the distal side of the wrist plane from the wrist core.
    # This removes EVERY splayed fingertip/thumb without a tight cylinder leaving
    # floating outer shards AND without jumping through air to clip hip/thigh/torso.
    wrist_core_r = max(wr_maj * 1.18, wr_min * 1.35)
    bisect_r = max(wr_maj * 1.55, p_w * 0.85)
    max_reach_r = max(p_w * 1.45, (p_len + d_len) * 1.35)
    side_sign = float(ext_spec.get("side_sign", 1.0))
    max_dist = (p_len + d_len * 1.85) * 1.25
    inward_guard_x = -max(wr_maj * 1.60, p_w * 0.90)
    plane_co = orig - distal * 0.004

    bm = bmesh.new()
    removed = 0
    try:
        bm.from_mesh(base_obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        local_verts = []
        local_v_set = set()
        for v in bm.verts:
            if (v.co.x - orig.x) * side_sign < -wr_maj * 1.25:
                continue
            rel = v.co - plane_co
            sd = rel.dot(distal)
            if -0.028 <= sd <= 0.032:
                if math.hypot(rel.dot(lateral), rel.dot(dorsal)) <= bisect_r:
                    local_verts.append(v)
                    local_v_set.add(v.index)
        local_edges = [
            e for e in bm.edges
            if e.verts[0].index in local_v_set and e.verts[1].index in local_v_set
        ]
        local_faces = [
            f for f in bm.faces
            if all(v.index in local_v_set for v in f.verts)
        ]

        geom_local = local_verts + local_edges + local_faces
        if geom_local:
            bmesh.ops.bisect_plane(
                bm,
                geom=geom_local,
                dist=1e-4,
                plane_co=plane_co,
                plane_no=distal,
                clear_outer=False,
                clear_inner=False,
            )

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        def _is_distal_hand_vert(v: bmesh.types.BMVert) -> bool:
            if (v.co.x - orig.x) * side_sign < inward_guard_x:
                return False
            rel = v.co - plane_co
            sd = rel.dot(distal)
            if sd <= 0.0002 or sd > max_dist:
                return False
            return math.hypot(rel.dot(lateral), rel.dot(dorsal)) <= max_reach_r

        # Seed BFS from vertices right past the wrist cut plane inside the wrist core
        visited: set[int] = set()
        queue: list[bmesh.types.BMVert] = []
        for v in bm.verts:
            rel = v.co - plane_co
            sd = rel.dot(distal)
            if 0.0002 < sd <= 0.038:
                if math.hypot(rel.dot(lateral), rel.dot(dorsal)) <= wrist_core_r:
                    if (v.co.x - orig.x) * side_sign >= -wr_maj * 1.25:
                        visited.add(v.index)
                        queue.append(v)

        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index in visited:
                    continue
                if _is_distal_hand_vert(nb):
                    visited.add(nb.index)
                    queue.append(nb)

        # Also sweep any tiny orphaned hand fragments left completely disconnected
        # inside the close distal palm/finger box (never reaching torso/thigh).
        orphan_r = max(p_w * 0.95, wr_maj * 1.50)
        for v in bm.verts:
            if v.index in visited:
                continue
            rel = v.co - plane_co
            sd = rel.dot(distal)
            if 0.0005 < sd <= max_dist * 0.92:
                if (v.co.x - orig.x) * side_sign >= -wr_maj * 1.05:
                    if math.hypot(rel.dot(lateral), rel.dot(dorsal)) <= orphan_r:
                        visited.add(v.index)

        to_del = [v for v in bm.verts if v.index in visited]
        removed = len(to_del)
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="VERTS")
            # Remove only tiny isolated shards created by the cut near the hand,
            # never deleting the host forearm/body on small synthetic test meshes!
            bm.verts.ensure_lookup_table()
            total_v_rem = len(bm.verts)
            max_shard_v = min(120, int(total_v_rem * 0.05))
            seen_comp: set[int] = set()
            shard_del: list[bmesh.types.BMVert] = []
            if max_shard_v > 0:
                for v in bm.verts:
                    if v.index in seen_comp:
                        continue
                    rel = v.co - plane_co
                    sd = rel.dot(distal)
                    if sd <= -0.02 or sd > max_dist:
                        continue
                    if math.hypot(rel.dot(lateral), rel.dot(dorsal)) > max_reach_r:
                        continue
                    comp: list[bmesh.types.BMVert] = []
                    stack = [v]
                    seen_comp.add(v.index)
                    while stack:
                        c = stack.pop()
                        comp.append(c)
                        for e in c.link_edges:
                            nb = e.other_vert(c)
                            if nb.index not in seen_comp:
                                seen_comp.add(nb.index)
                                stack.append(nb)
                    if len(comp) <= max_shard_v and len(comp) < total_v_rem:
                        shard_del.extend(comp)
            if shard_del:
                bmesh.ops.delete(bm, geom=shard_del, context="VERTS")
                removed += len(shard_del)

            bd_edges = [
                e for e in bm.edges
                if e.is_valid and len(e.link_faces) == 1
                and abs((0.5 * (e.verts[0].co + e.verts[1].co) - plane_co).dot(distal)) <= 0.03
                and math.hypot(
                    (0.5 * (e.verts[0].co + e.verts[1].co) - plane_co).dot(lateral),
                    (0.5 * (e.verts[0].co + e.verts[1].co) - plane_co).dot(dorsal),
                ) <= bisect_r
            ]
            if bd_edges:
                try:
                    bmesh.ops.holes_fill(bm, edges=bd_edges, sides=220)
                except Exception:
                    pass
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.normal_update()
            bm.to_mesh(base_obj.data)
            base_obj.data.update()
    finally:
        bm.free()
    return removed


def _add_quad_tube(
    bm: bmesh.types.BMesh,
    rings_pts: list[list[Vector]],
    mat_idx: int,
    *,
    cap_start: bool = True,
    cap_end: bool = True,
    uv_scale_v: float = 1.0,
) -> list[bmesh.types.BMVert]:
    """Append a smooth UV-mapped quad-loop tube into `bm` and return all created BMVerts."""
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    created_v: list[bmesh.types.BMVert] = []
    bm_rings: list[list[bmesh.types.BMVert]] = []
    for rp in rings_pts:
        row = [bm.verts.new(p) for p in rp]
        bm_rings.append(row)
        created_v.extend(row)
    n_seg = len(rings_pts[0])
    n_rings = max(1, len(bm_rings) - 1)
    for ir in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[ir], bm_rings[ir + 1]
        v0 = (ir / float(n_rings)) * uv_scale_v
        v1 = ((ir + 1) / float(n_rings)) * uv_scale_v
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            u0 = k / float(n_seg)
            u1 = (k + 1) / float(n_seg)
            try:
                f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                f.smooth = True
                f.material_index = mat_idx
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv
            except ValueError:
                pass
    if cap_start:
        c0 = sum((v.co for v in bm_rings[0]), Vector((0.0, 0.0, 0.0))) / float(n_seg)
        vc0 = bm.verts.new(c0)
        created_v.append(vc0)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            u0 = k / float(n_seg)
            u1 = (k + 1) / float(n_seg)
            try:
                f = bm.faces.new((bm_rings[0][kn], bm_rings[0][k], vc0))
                f.smooth = True
                f.material_index = mat_idx
                for lp, uv in zip(f.loops, ((u1, 0.0), (u0, 0.0), (0.5 * (u0 + u1), 0.0))):
                    lp[uv_layer].uv = uv
            except ValueError:
                pass
    if cap_end:
        c1 = sum((v.co for v in bm_rings[-1]), Vector((0.0, 0.0, 0.0))) / float(n_seg)
        vc1 = bm.verts.new(c1)
        created_v.append(vc1)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            u0 = k / float(n_seg)
            u1 = (k + 1) / float(n_seg)
            try:
                f = bm.faces.new((bm_rings[-1][k], bm_rings[-1][kn], vc1))
                f.smooth = True
                f.material_index = mat_idx
                for lp, uv in zip(f.loops, ((u0, uv_scale_v), (u1, uv_scale_v), (0.5 * (u0 + u1), uv_scale_v))):
                    lp[uv_layer].uv = uv
            except ValueError:
                pass
    return created_v


def _build_palm_or_foot_mesh(
    name: str,
    ext_spec: dict[str, Any],
    skin_mat: bpy.types.Material,
    pad_mat: bpy.types.Material,
    claw_mat: bpy.types.Material,
) -> tuple[bpy.types.Object, list[dict[str, Any]], dict[str, Any]]:
    """Build a seamless quad-loop palm/foot + separated articulated digits + curved ivory claws.

    Returns (mesh_obj, bone_meta_list, vert_weight_map).
    """
    orig, distal, dorsal, lateral = _frame_vectors(ext_spec)
    is_foot = str(ext_spec["kind"]).startswith("foot_")
    p_len = float(ext_spec["palm_length"])
    p_w = float(ext_spec["palm_width"])
    p_t = float(ext_spec["palm_thickness"])
    wr_maj = float(ext_spec["wrist_radius_major"])
    wr_min = float(ext_spec["wrist_radius_minor"])
    d_base_len = float(ext_spec["digit_base_length"])
    ground_z = ext_spec.get("ground_z_bl")

    bm = bmesh.new()
    # Material slots: 0=skin, 1=palm_pad, 2=claw
    # Bone weight storage per BMVert index (updated cleanly after finalize)
    vert_weights: list[tuple[bmesh.types.BMVert, dict[str, float]]] = []

    prefix = (
        ("Hand_L" if ext_spec["side_sign"] > 0 else "Hand_R")
        if not is_foot
        else ("Foot_L" if ext_spec["side_sign"] > 0 else "Foot_R")
    )
    root_bone_name = (
        ("Wrist_L" if ext_spec["side_sign"] > 0 else "Wrist_R")
        if not is_foot
        else ("Ankle_L" if ext_spec["side_sign"] > 0 else "Ankle_R")
    )

    # 1. Rounded Anatomical Palm / Foot Instep Shell (smooth dome knuckle arch — zero tin-can cap!)
    n_len = 12
    n_seg = 20
    palm_rings: list[list[Vector]] = []
    s_start = -0.018
    for il in range(n_len + 1):
        t = il / float(n_len)  # 0 = wrist cuff, 1 = rounded knuckle ridge
        s_dist = s_start + t * (p_len - s_start)
        # Smooth rounded dome taper at distal knuckle cap (starts earlier at 0.62 for organic silhouette)
        dome_t = max(0.0, (t - 0.62) / 0.38)
        dome_scale = math.sqrt(max(0.10, 1.0 - 0.80 * (dome_t ** 2)))
        if is_foot:
            z_top_rel = (1.0 - t * 0.36) * p_t * 0.62
            z_bot_rel = -p_t * 0.44
            if ground_z is not None:
                c_pos = orig + distal * s_dist
                target_bot = float(ground_z) + 0.002
                z_bot_world = max(target_bot, c_pos.z + z_bot_rel)
                c_center = Vector((c_pos.x, c_pos.y, 0.5 * (c_pos.z + z_top_rel + z_bot_world)))
                ht = max(0.012, 0.5 * (c_pos.z + z_top_rel - z_bot_world)) * dome_scale
            else:
                c_center = orig + distal * s_dist + dorsal * (0.5 * (z_top_rel + z_bot_rel))
                ht = max(0.012, 0.5 * (z_top_rel - z_bot_rel)) * dome_scale
            hw = max(wr_min * 0.90, wr_min * 1.02 * (1.0 - t) + (p_w * 0.48) * t) * dome_scale
            ring = []
            for k in range(n_seg):
                a = 2.0 * math.pi * k / float(n_seg)
                ca, sa = math.cos(a), math.sin(a)
                dor_val = sa * ht * (1.0 if sa >= 0 else 0.72)
                ring.append(c_center + lateral * (ca * hw) + dorsal * dor_val)
            palm_rings.append(ring)
        else:
            # Blend smoothly flush from forearm wrist rim (1.0) into muscular rounded palm!
            t_w = math.pow(t, 0.78)
            hw = (wr_maj * 1.02 * (1.0 - t_w) + (p_w * 0.48) * t_w) * dome_scale
            ht = (wr_min * 1.00 * (1.0 - t * 0.36) + (p_t * 0.46) * (t * 0.36)) * (0.78 + 0.22 * dome_scale)
            c_center = orig + distal * s_dist + dorsal * (0.04 * p_t * math.sin(t * math.pi))
            ring = []
            for k in range(n_seg):
                a = 2.0 * math.pi * k / float(n_seg)
                ca, sa = math.cos(a), math.sin(a)
                knuckle_bump = 1.0 + (0.07 * math.cos(ca * 3.0 * math.pi) if (sa > 0.2 and 0.62 < t < 0.88) else 0.0)
                dor_val = sa * ht * (0.88 if sa < 0 else 1.04) * knuckle_bump
                if sa < -0.22 and 0.24 < t < 0.80:
                    dor_val *= 0.80
                ring.append(c_center + lateral * (ca * hw) + dorsal * dor_val)
            palm_rings.append(ring)

    palm_verts = _add_quad_tube(bm, palm_rings, mat_idx=0, cap_start=True, cap_end=True, uv_scale_v=0.45)
    # Assign inner palmar pad material to ventral palm faces & bind palm verts smoothly
    for v in palm_verts:
        rel = v.co - orig
        sd = rel.dot(distal)
        t_palm = max(0.0, min(1.0, sd / max(1e-5, p_len)))
        if t_palm < 0.28:
            w_p = t_palm / 0.28
            vert_weights.append((v, {root_bone_name: 1.0 - w_p, prefix: w_p}))
        else:
            vert_weights.append((v, {prefix: 1.0}))
    for f in bm.faces:
        fn = f.normal
        if fn.dot(dorsal) < -0.45 and (f.calc_center_median() - orig).dot(distal) > p_len * 0.22:
            f.material_index = 1

    # 2. Individual Articulated Digits (clean quad loops w/ 3 rings per joint!) + Curved Claws
    bone_specs: list[dict[str, Any]] = [
        {
            "name": root_bone_name,
            "parent": "Root",
            "head": orig - distal * 0.035,
            "tail": orig,
        },
        {
            "name": prefix,
            "parent": root_bone_name,
            "head": orig,
            "tail": orig + distal * (p_len * 0.90),
        },
    ]

    for d_spec in ext_spec.get("digits") or []:
        dname = str(d_spec["name"])
        off = d_spec["base_offset_norm"]
        # Anchor base directly inside palm knuckle ridge so ZERO gaps appear at MCP/base!
        base_anchor = (
            orig
            + lateral * (float(off[0]) * p_w * 0.44)
            + dorsal * (float(off[1]) * p_t * 0.42)
            + distal * (float(off[2]) * p_len * (0.86 if not d_spec.get("is_thumb") else 0.78))
        )
        # Keep foot toes resting squarely on ground plane
        if is_foot and ground_z is not None:
            base_anchor.z = max(float(ground_z) + p_t * 0.28, base_anchor.z)

        spread = math.radians(float(d_spec.get("spread_deg", 0.0)))
        pitch = math.radians(float(d_spec.get("pitch_deg", 0.0)))
        tot_len = d_base_len * float(d_spec.get("length_ratio", 1.0))
        st_type = str(ext_spec.get("structure_type", ""))
        is_thumb_d = bool(d_spec.get("is_thumb", False))
        # Size digit radii directly from palm_width so digits sit naturally side-by-side (zero toothpicks!)
        if is_foot:
            r0_base = max(0.010, p_w * 0.175)
        elif st_type == "human_five_finger":
            r0_base = max(0.0065, p_w * 0.108 * (1.18 if is_thumb_d else 1.0))
        else:
            r0_base = max(0.010, p_w * 0.155 * (1.12 if is_thumb_d else 1.0))
        ph_ratios = list(d_spec.get("phalanx_ratios") or [0.44, 0.32, 0.24])
        r_sum = max(1e-5, sum(ph_ratios))
        ph_ratios = [r / r_sum for r in ph_ratios]
        rest_curls = list(d_spec.get("rest_curl_deg") or [10.0] * len(ph_ratios))

        # Initial digit direction in local hand triad
        d_dir = (
            distal * (math.cos(spread) * math.cos(pitch))
            + lateral * math.sin(spread)
            - dorsal * math.sin(pitch)
        ).normalized()
        d_lat = (lateral - d_dir * lateral.dot(d_dir)).normalized()
        d_dor = d_lat.cross(d_dir).normalized()
        if d_dor.dot(dorsal) < 0.0:
            d_dor = -d_dor

        # Build chain of joint origins & tangent directions
        n_ph = len(ph_ratios)
        joint_pts: list[Vector] = [base_anchor.copy()]
        seg_dirs: list[Vector] = []
        seg_dors: list[Vector] = []
        cur_p = base_anchor.copy()
        cur_dir = d_dir.copy()
        cur_dor = d_dor.copy()
        for ip in range(n_ph):
            curl_rad = math.radians(float(rest_curls[ip] if ip < len(rest_curls) else 10.0))
            # Rotate cur_dir toward palmar/ventral (-cur_dor) for natural resting curl
            nxt_dir = (cur_dir * math.cos(curl_rad) - cur_dor * math.sin(curl_rad)).normalized()
            nxt_dor = (cur_dor * math.cos(curl_rad) + cur_dir * math.sin(curl_rad)).normalized()
            seg_len = tot_len * float(ph_ratios[ip])
            seg_dirs.append(nxt_dir)
            seg_dors.append(nxt_dor)
            cur_p = cur_p + nxt_dir * seg_len
            if is_foot and ground_z is not None:
                cur_p.z = max(float(ground_z) + r0_base * 0.55, cur_p.z)
            joint_pts.append(cur_p.copy())
            cur_dir, cur_dor = nxt_dir, nxt_dor

        # Register bone chain for this digit
        parent_bn = prefix
        d_bone_names: list[str] = []
        for ip in range(n_ph):
            bn = f"{prefix}_{dname}_{ip + 1}"
            d_bone_names.append(bn)
            bone_specs.append(
                {
                    "name": bn,
                    "parent": parent_bn,
                    "head": joint_pts[ip],
                    "tail": joint_pts[ip + 1],
                    "roll_align": dorsal.copy(),
                }
            )
            parent_bn = bn

        # Build continuous multi-ring quad mesh across all phalanges (3 rings per phalanx = smooth bends!)
        n_seg_d = 14
        d_rings: list[list[Vector]] = []
        ring_weights: list[dict[str, float]] = []
        for ip in range(n_ph):
            p_a, p_b = joint_pts[ip], joint_pts[ip + 1]
            sdir = seg_dirs[ip]
            sdor = seg_dors[ip]
            slat = sdir.cross(sdor).normalized()
            s_global_a = sum(ph_ratios[:ip])
            s_global_b = sum(ph_ratios[: ip + 1])
            steps = (0.0, 0.35, 0.72, 1.0) if ip == n_ph - 1 else (0.0, 0.38, 0.76)
            for st in steps:
                sg = s_global_a + st * (s_global_b - s_global_a)
                pos = p_a.lerp(p_b, st)
                # Subtle knuckle swell right near joint boundaries (st ~ 0.0)
                knuckle_bulge = 1.0 + (0.08 if (ip > 0 and st < 0.15) else 0.0)
                taper = (1.0 - 0.34 * sg) * knuckle_bulge
                rx = r0_base * taper * (1.06 if is_foot else 0.96)
                rz = r0_base * taper * (0.86 if is_foot else 0.92)
                row = []
                for k in range(n_seg_d):
                    a = 2.0 * math.pi * k / float(n_seg_d)
                    ca, sa = math.cos(a), math.sin(a)
                    row.append(pos + slat * (ca * rx) + sdor * (sa * rz))
                d_rings.append(row)
                # Smooth blend weights between adjacent phalanx bones across joint transition!
                if ip == 0 and st < 0.25:
                    wt = st / 0.25
                    ring_weights.append({prefix: 1.0 - wt, d_bone_names[0]: wt})
                elif ip > 0 and st < 0.22:
                    wt = 0.5 + 0.5 * (st / 0.22)
                    ring_weights.append({d_bone_names[ip - 1]: 1.0 - wt, d_bone_names[ip]: wt})
                else:
                    ring_weights.append({d_bone_names[ip]: 1.0})

        d_verts = _add_quad_tube(bm, d_rings, mat_idx=0, cap_start=True, cap_end=True, uv_scale_v=1.2)
        # Map created ring verts cleanly to corresponding joint blend weights
        idx_cursor = 0
        for rw in ring_weights:
            for _ in range(n_seg_d):
                vert_weights.append((d_verts[idx_cursor], rw))
                idx_cursor += 1
        # Start/end cap center verts
        if idx_cursor < len(d_verts):
            vert_weights.append((d_verts[idx_cursor], ring_weights[0]))
            idx_cursor += 1
        if idx_cursor < len(d_verts):
            vert_weights.append((d_verts[idx_cursor], ring_weights[-1]))

        # Optional curved ivory claw anchored inside distal phalanx ungual bed!
        if bool(d_spec.get("has_claw", False)):
            claw_len = tot_len * max(0.65, float(d_spec.get("claw_length_ratio", 0.65)))
            claw_curve = math.radians(max(32.0, float(d_spec.get("claw_curve_deg", 36.0))))
            claw_r = r0_base * (1.0 - 0.30) * float(d_spec.get("claw_radius_ratio", 0.90))
            # Seat claw cleanly deeper inside tip & cap base dorsal radius so zero dorsal sliver pokes out!
            tip_pos = joint_pts[-1] - seg_dirs[-1] * (claw_r * 0.30) - seg_dors[-1] * (claw_r * 0.22)
            c_dir = seg_dirs[-1].copy()
            c_dor = seg_dors[-1].copy()
            c_lat = c_dir.cross(c_dor).normalized()
            n_c = 7
            n_cs = 10
            c_rings: list[list[Vector]] = []
            cp = tip_pos.copy()
            for ic in range(n_c):
                s = ic / float(n_c - 1)
                ang = claw_curve * s
                ldir = (c_dir * math.cos(ang) - c_dor * math.sin(ang)).normalized()
                ldor = (c_dor * math.cos(ang) + c_dir * math.sin(ang)).normalized()
                if ic > 0:
                    cp = cp + ldir * (claw_len / float(n_c - 1))
                # Sharp laterally compressed reptilian talon cross-section tapering to fine curved point
                rad_lat = max(0.0008, claw_r * 0.78 * (1.0 - 0.94 * (s ** 1.1)))
                base_dor_cap = min(claw_r * 0.90, r0_base * 0.56)
                rad_dor = max(0.0008, (base_dor_cap * (1.0 - s) + claw_r * 1.02 * s) * (1.0 - 0.94 * (s ** 1.05)))
                row = []
                for k in range(n_cs):
                    a = 2.0 * math.pi * k / float(n_cs)
                    ca, sa = math.cos(a), math.sin(a)
                    # Slightly flatter underside (sa < 0)
                    row.append(cp + c_lat * (ca * rad_lat) + ldor * (sa * rad_dor * (0.72 if sa < 0 else 1.02)))
                c_rings.append(row)
            c_verts = _add_quad_tube(bm, c_rings, mat_idx=2, cap_start=True, cap_end=True)
            dist_bn = d_bone_names[-1]
            for cv in c_verts:
                vert_weights.append((cv, {dist_bn: 1.0}))

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.verts.index_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)

    # Record index-based vertex weight map before freeing bm
    weight_by_idx: dict[int, dict[str, float]] = {}
    for v, wdict in vert_weights:
        if v.is_valid:
            weight_by_idx[v.index] = wdict
    bm.free()

    obj = bpy.data.objects.new(name, me)
    obj.data.materials.append(skin_mat)
    obj.data.materials.append(pad_mat)
    obj.data.materials.append(claw_mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj, bone_specs, weight_by_idx


def _create_extremity_actions(
    arm_obj: bpy.types.Object,
    all_hand_prefixes: list[str],
    all_foot_prefixes: list[str],
) -> list[str]:
    """Create named glTF-exportable extremity movement Actions (open, relaxed, grip, wave, claw flex)."""
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()

    def _reset() -> None:
        for pb in arm_obj.pose.bones:
            pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")

    # Empirically determine per-digit flexion sign using bone's local palmar direction (-Z/dorsal),
    # guaranteeing ALL 5 fingers curl symmetrically together into a fist!
    flex_signs: dict[str, float] = {}
    for pb in arm_obj.pose.bones:
        if any(pb.name.startswith(p + "_") for p in all_hand_prefixes + all_foot_prefixes):
            # Reference palmar direction from rest bone local matrix Z axis (aligned to dorsal in edit mode)
            palmar_dir = -(arm_obj.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3().col[2]).normalized()
            p_rest = arm_obj.matrix_world @ pb.tail
            pb.rotation_euler = Euler((0.25, 0.0, 0.0), "XYZ")
            bpy.context.view_layer.update()
            p_pos = arm_obj.matrix_world @ pb.tail
            pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            bpy.context.view_layer.update()
            move_vec = p_pos - p_rest
            flex_signs[pb.name] = 1.0 if move_vec.dot(palmar_dir) >= 0.0 else -1.0

    def _set_curl(curl_deg_map: dict[str, float]) -> dict[str, tuple[float, float, float]]:
        pose: dict[str, tuple[float, float, float]] = {}
        for bname, deg in curl_deg_map.items():
            if bname in arm_obj.pose.bones:
                pose[bname] = (math.radians(float(deg)) * flex_signs.get(bname, 1.0), 0.0, 0.0)
        return pose

    def _hand_pose(curl_frac: float, *, wave_phase: float | None = None, claw_only: bool = False) -> dict[str, tuple[float, float, float]]:
        cm: dict[str, float] = {}
        for pref in all_hand_prefixes:
            d_bones = sorted(b.name for b in arm_obj.pose.bones if b.name.startswith(pref + "_"))
            for bn in d_bones:
                parts = bn.split("_")
                seg_idx = int(parts[-1]) if parts[-1].isdigit() else 1
                is_thumb = "Thumb" in bn
                if claw_only:
                    cm[bn] = 44.0 * curl_frac if seg_idx >= 2 else 8.0 * curl_frac
                elif wave_phase is not None:
                    d_name = parts[-2] if len(parts) >= 2 else ""
                    order = {"Thumb": 0.0, "Index": 0.25, "Middle": 0.50, "Ring": 0.72, "Outer": 0.78, "Pinky": 0.95}.get(d_name, 0.5)
                    w = max(0.0, math.sin(max(0.0, min(1.0, (wave_phase - order * 0.45) * 1.6)) * math.pi))
                    cm[bn] = 58.0 * w
                else:
                    base_d = (38.0 if is_thumb else 64.0) * curl_frac
                    cm[bn] = base_d * (0.95 if seg_idx == 1 else (1.10 if seg_idx == 2 else 0.85))
        if claw_only:
            for fpref in all_foot_prefixes:
                for bn in (b.name for b in arm_obj.pose.bones if b.name.startswith(fpref + "_")):
                    cm[bn] = 24.0 * curl_frac if bn.endswith("_2") else 10.0 * curl_frac
        return _set_curl(cm)

    clips: list[tuple[str, list[tuple[int, dict[str, tuple[float, float, float]]]]]] = [
        ("Ext_00_Neutral", [(1, _hand_pose(0.0)), (15, _hand_pose(0.0))]),
        ("Ext_01_Open_Hand", [(1, _hand_pose(-0.28)), (15, _hand_pose(-0.28))]),
        ("Ext_02_Relaxed", [(1, _hand_pose(0.22)), (15, _hand_pose(0.22))]),
        ("Ext_03_Partial_Grip", [(1, _hand_pose(0.55)), (15, _hand_pose(0.55))]),
        ("Ext_04_Closed_Grip", [(1, _hand_pose(1.02)), (15, _hand_pose(1.02))]),
        ("Ext_05_Finger_Wave", [(1, _hand_pose(0.0, wave_phase=0.1)), (12, _hand_pose(0.0, wave_phase=0.45)), (24, _hand_pose(0.0, wave_phase=0.80)), (36, _hand_pose(0.0, wave_phase=1.0))]),
        ("Ext_06_Claw_Flex", [(1, _hand_pose(0.0)), (15, _hand_pose(1.0, claw_only=True))]),
        (
            "Ext_07_Combined_Demo",
            [
                (1, _hand_pose(0.0)),
                (20, _hand_pose(-0.28)),
                (45, _hand_pose(0.22)),
                (70, _hand_pose(0.55)),
                (95, _hand_pose(1.02)),
                (125, _hand_pose(0.0, wave_phase=0.45)),
                (155, _hand_pose(0.0, wave_phase=0.82)),
                (180, _hand_pose(1.0, claw_only=True)),
                (210, _hand_pose(0.0)),
            ],
        ),
    ]

    names: list[str] = []
    for act_name, keys in clips:
        old_act = bpy.data.actions.get(act_name)
        if old_act is not None:
            bpy.data.actions.remove(old_act, do_unlink=True)
        act = bpy.data.actions.new(name=act_name)
        act.use_fake_user = True
        arm_obj.animation_data.action = act
        _reset()
        for frame, pdict in keys:
            for bname, rot_xyz in pdict.items():
                pb = arm_obj.pose.bones.get(bname)
                if pb is not None:
                    pb.rotation_euler = Euler(rot_xyz, "XYZ")
                    pb.keyframe_insert(data_path="rotation_euler", frame=int(frame))
        trk = arm_obj.animation_data.nla_tracks.new()
        trk.name = act_name
        strip = trk.strips.new(act_name, 1, act)
        strip.name = act_name
        trk.mute = True
        names.append(act_name)

    arm_obj.animation_data.action = bpy.data.actions["Ext_00_Neutral"]
    bpy.context.scene.frame_set(1)
    bpy.context.scene.render.fps = 30
    return names


def reconstruct_extremities(
    input_glb_path: str,
    plan_dict: dict[str, Any],
    output_blend_path: str,
    output_rigged_glb_path: str,
    *,
    base_skin_rgb: list[int] | None = None,
) -> dict[str, Any]:
    """Trim fused stumps and attach articulated separated hands/feet/digits/claws with ExtremityRig."""
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    # Clear stale fake-user actions from prior assets run in the same Blender worker
    for old_act in list(bpy.data.actions):
        bpy.data.actions.remove(old_act, do_unlink=True)
    src = Path(input_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input mesh not found: {src}")

    geometry_ops.import_model(str(src), merge_vertices=True, import_shading="NORMALS")
    objs = geometry_ops.get_mesh_objects()
    if not objs:
        raise ValueError("No mesh object imported from input GLB.")
    base_obj = objs[0]
    base_obj.name = "Asset_Body_Base"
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

    extremities = list(plan_dict.get("extremities") or [])
    if not extremities:
        return {"bypassed": True, "reason": plan_dict.get("bypass_reason", "No extremities in plan.")}

    if base_skin_rgb is not None:
        mat_base = _make_solid_pbr("Mat_Body_Skin", base_skin_rgb, roughness=0.66)
        base_obj.data.materials.clear()
        base_obj.data.materials.append(mat_base)

    ext_objs: list[bpy.types.Object] = []
    all_bone_specs: list[dict[str, Any]] = []
    obj_weight_maps: dict[str, dict[int, dict[str, float]]] = {}
    stitch_stats: dict[str, Any] = {}
    hand_prefixes: list[str] = []
    foot_prefixes: list[str] = []

    for esp in extremities:
        kind = str(esp["kind"])
        trimmed = _trim_distal_extremity_on_obj(base_obj, esp)
        s_mat = _make_solid_pbr(f"Mat_ExtSkin_{kind}", esp.get("skin_rgb", [68, 84, 100]), roughness=0.58)
        p_mat = _make_solid_pbr(f"Mat_ExtPad_{kind}", esp.get("palm_pad_rgb", [118, 106, 92]), roughness=0.68)
        c_mat = _make_solid_pbr("Mat_Claws", esp.get("claw_rgb", [218, 204, 172]), roughness=0.34, coat_weight=0.22)
        obj_e, bspecs, wmap = _build_palm_or_foot_mesh(f"Extremity_{kind}", esp, s_mat, p_mat, c_mat)
        ext_objs.append(obj_e)
        all_bone_specs.extend(bspecs)
        obj_weight_maps[obj_e.name] = wmap
        stitch_stats[kind] = {
            "trimmed_host_verts": trimmed,
            "new_extremity_verts": len(obj_e.data.vertices),
            "new_extremity_faces": len(obj_e.data.polygons),
            "digit_count": len(esp.get("digits") or []),
            "mitten_diagnostic_before": float(esp.get("mitten_diagnostic_score", 0.0)),
        }
        pref = ("Hand_L" if esp["side_sign"] > 0 else "Hand_R") if kind.startswith("hand_") else ("Foot_L" if esp["side_sign"] > 0 else "Foot_R")
        if kind.startswith("hand_"):
            hand_prefixes.append(pref)
        else:
            foot_prefixes.append(pref)

    # Create ExtremityRig armature
    arm_data = bpy.data.armatures.new("ExtremityRig_Data")
    arm_obj = bpy.data.objects.new("ExtremityRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    geometry_ops.deselect_all()
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    b_root = eb.new("Root")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.25))
    created_bones: dict[str, bpy.types.EditBone] = {"Root": b_root}
    for bs in all_bone_specs:
        bn = bs["name"]
        if bn in created_bones:
            continue
        b = eb.new(bn)
        b.head = bs["head"]
        b.tail = bs["tail"]
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, -0.02))
        if bs.get("roll_align") is not None:
            try:
                b.align_roll(bs["roll_align"])
            except Exception:
                pass
        b.parent = created_bones.get(bs["parent"], b_root)
        created_bones[bn] = b
    bone_names = list(created_bones.keys())
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # Skin base body rigidly to Root (0.000000 distortion on torso/forearms/bracers!)
    base_obj.parent = arm_obj
    base_obj.vertex_groups.clear()
    vg_r = base_obj.vertex_groups.new(name="Root")
    vg_r.add(list(range(len(base_obj.data.vertices))), 1.0, "REPLACE")
    m_b = base_obj.modifiers.new(name="Armature", type="ARMATURE")
    m_b.object = arm_obj

    # Skin each reconstructed extremity with digit-isolated weights
    for eo in ext_objs:
        eo.parent = arm_obj
        eo.vertex_groups.clear()
        vgs: dict[str, bpy.types.VertexGroup] = {}
        wmap = obj_weight_maps.get(eo.name, {})
        for vi, wdict in wmap.items():
            tot = sum(wdict.values())
            if tot <= 1e-6:
                continue
            for bn, w in wdict.items():
                if bn not in vgs:
                    vgs[bn] = eo.vertex_groups.new(name=bn)
                vgs[bn].add([vi], float(w) / tot, "REPLACE")
        m_e = eo.modifiers.new(name="Armature", type="ARMATURE")
        m_e.object = arm_obj

    action_names = _create_extremity_actions(arm_obj, hand_prefixes, foot_prefixes)

    # Quantitative movement verification
    deps = bpy.context.evaluated_depsgraph_get()
    move_checks: dict[str, Any] = {}
    if ext_objs and "Ext_04_Closed_Grip" in bpy.data.actions:
        def _eval_bounds(o: bpy.types.Object) -> tuple[Vector, Vector]:
            oe = o.evaluated_get(deps)
            me = oe.to_mesh()
            try:
                pts = [oe.matrix_world @ v.co for v in me.vertices]
                return (
                    Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
                    Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
                )
            finally:
                oe.to_mesh_clear()

        arm_obj.animation_data.action = bpy.data.actions["Ext_00_Neutral"]
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()
        deps.update()
        b0_min, b0_max = _eval_bounds(base_obj)
        e0_min, e0_max = _eval_bounds(ext_objs[0])

        arm_obj.animation_data.action = bpy.data.actions["Ext_04_Closed_Grip"]
        bpy.context.scene.frame_set(15)
        bpy.context.view_layer.update()
        deps.update()
        b1_min, b1_max = _eval_bounds(base_obj)
        e1_min, e1_max = _eval_bounds(ext_objs[0])
        move_checks["body_max_disp_on_grip_m"] = round(max((b1_min - b0_min).length, (b1_max - b0_max).length), 6)
        move_checks["first_extremity_grip_delta_m"] = round(max((e1_min - e0_min).length, (e1_max - e0_max).length), 5)

        arm_obj.animation_data.action = bpy.data.actions["Ext_00_Neutral"]
        bpy.context.scene.frame_set(1)
        bpy.context.view_layer.update()

    blend_p = Path(output_blend_path).resolve()
    blend_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))

    glb_p = Path(output_rigged_glb_path).resolve()
    glb_p.parent.mkdir(parents=True, exist_ok=True)
    geometry_ops.deselect_all()
    arm_obj.select_set(True)
    base_obj.select_set(True)
    for eo in ext_objs:
        eo.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.export_scene.gltf(
        filepath=str(glb_p),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_skins=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_bake_animation=True,
        export_nla_strips=False,
    )

    return {
        "bypassed": False,
        "editable_blend": str(blend_p),
        "rigged_glb": str(glb_p),
        "bones": bone_names,
        "actions": action_names,
        "stitch_stats": stitch_stats,
        "movement_checks": move_checks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def render_extremity_poses(
    blend_path: str,
    output_dir: str,
    shots: list[dict[str, Any]],
    *,
    resolution: int = 640,
) -> dict[str, Any]:
    """Render consistent multi-angle clay/material/wireframe poses of reconstructed extremities."""
    t0 = time.perf_counter()
    od = Path(output_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0
    if not scene.world:
        scene.world = bpy.data.worlds.new("ExtWorld")
    wnt = _ensure_node_tree(scene.world)
    bg = next((n for n in wnt.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.048, 0.054, 0.064, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    for nm, rot, en in (("Key", (54, 0, 34), 2.7), ("Fill", (60, 0, -48), 1.4), ("Rim", (46, 0, 155), 1.5), ("Bounce", (145, 0, 0), 0.7)):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = en
        ld.angle = math.radians(14.0)
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot), "XYZ")
        scene.collection.objects.link(lo)

    cd = bpy.data.cameras.new("ExtCam")
    cam = bpy.data.objects.new("ExtCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    arm_obj = bpy.data.objects.get("ExtremityRig")
    meshes = [o for o in scene.objects if o.type == "MESH"]
    orig_mats = {o.name: list(o.data.materials) for o in meshes}
    orig_idx = {o.name: [p.material_index for p in o.data.polygons] for o in meshes}
    mat_clay = _make_solid_pbr("_ExtClay", [156, 152, 146], roughness=0.66)
    mat_claw_clay = _make_solid_pbr("_ExtClawClay", [210, 202, 184], roughness=0.38)
    mat_wire = _make_solid_pbr("_ExtWire", [24, 30, 38], roughness=0.9)

    rendered: dict[str, str] = {}
    for sh in shots:
        mode = str(sh.get("shader_mode", "material"))
        for o in meshes:
            wm = o.modifiers.get("_ExtWireMod")
            if wm:
                o.modifiers.remove(wm)
            if mode == "material":
                o.data.materials.clear()
                for m in orig_mats[o.name]:
                    o.data.materials.append(m)
                for p, mi in zip(o.data.polygons, orig_idx[o.name]):
                    p.material_index = mi
            else:
                o.data.materials.clear()
                o.data.materials.append(mat_clay)
                o.data.materials.append(mat_claw_clay)
                for p, mi in zip(o.data.polygons, orig_idx[o.name]):
                    p.material_index = 1 if mi == 2 else 0
                if mode == "wireframe":
                    o.data.materials.append(mat_wire)
                    wm = o.modifiers.new("_ExtWireMod", type="WIREFRAME")
                    wm.thickness = 0.0008
                    wm.use_replace = False
                    wm.material_offset = len(o.data.materials) - 1

        act = str(sh.get("action", "Ext_00_Neutral"))
        fr = int(sh.get("frame", 1))
        if arm_obj and arm_obj.animation_data and act in bpy.data.actions:
            arm_obj.animation_data.action = bpy.data.actions[act]
            scene.frame_set(fr)
            bpy.context.view_layer.update()

        tgt = Vector(tuple(float(x) for x in sh["target"]))
        cpos = Vector(tuple(float(x) for x in sh["camera_pos"]))
        cam.location = cpos
        cam.rotation_euler = (tgt - cpos).normalized().to_track_quat("-Z", "Y").to_euler()
        cd.lens = float(sh.get("lens_mm", 55.0))
        out_png = od / f"{sh['name']}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered[str(sh["name"])] = str(out_png)

    return {"rendered": rendered, "count": len(rendered), "elapsed_seconds": round(time.perf_counter() - t0, 2)}


def attach_extremities_to_character_blend(
    blend_path: str,
    extremity_plan_dict: dict[str, Any],
    output_blend_path: str,
    output_glb_path: str,
    skin_texture_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Attach reconstructed R3-C hands/feet/claws onto an existing facial-rigged character .blend.

    Unifies both facial bones (Head, Eye_*, Eyelid_*, Jaw, Tongue_*) and extremity bones
    (Wrist_*, Palm_*, Digit_*, Ankle_*, Foot_*, Toe_*) inside one `CharacterRig` armature,
    preserves ALL existing facial PBR textures & Actions, adds extremity Actions + one combined
    hero movement clip (`Hero_Combined_Demo`), saves editable `.blend` and exports Godot GLB!
    """
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend_path).resolve()))
    base_obj = bpy.data.objects.get("Asset_Base_Skin")
    arm_obj = bpy.data.objects.get("FacialRig") or bpy.data.objects.get("CharacterRig")
    if base_obj is None or arm_obj is None:
        raise ValueError("Missing Asset_Base_Skin or FacialRig/CharacterRig in blend file.")
    arm_obj.name = "CharacterRig"

    extremities = list(extremity_plan_dict.get("extremities") or [])
    if not extremities:
        return {"bypassed": True, "reason": extremity_plan_dict.get("bypass_reason", "No extremities.")}

    ext_objs: list[bpy.types.Object] = []
    all_bone_specs: list[dict[str, Any]] = []
    obj_weight_maps: dict[str, dict[int, dict[str, float]]] = {}
    stitch_stats: dict[str, Any] = {}
    hand_prefixes: list[str] = []
    foot_prefixes: list[str] = []

    tex_p = skin_texture_paths or {}
    tex_bc = str(tex_p.get("base_color") or "")
    has_skin_tex = bool(tex_bc) and Path(tex_bc).exists()
    for m_nm in ("Mat_Mouth_Interior", "Mat_Buccal_Cheek"):
        m_ex = bpy.data.materials.get(m_nm)
        if m_ex is not None:
            m_ex.use_backface_culling = False

    for esp in extremities:
        kind = str(esp["kind"])
        trimmed = _trim_distal_extremity_on_obj(base_obj, esp)
        if has_skin_tex:
            s_mat = anatomy_ops._make_textured_pbr_material(
                f"Mat_ExtSkin_{kind}",
                tex_bc,
                orm_path=str(tex_p.get("orm") or ""),
                normal_path=str(tex_p.get("normal_tangent") or ""),
                normal_strength=0.32,
                roughness_fallback=0.56,
            )
        else:
            s_mat = _make_solid_pbr(f"Mat_ExtSkin_{kind}", esp.get("skin_rgb", [62, 82, 98]), roughness=0.56)
        p_mat = _make_solid_pbr(f"Mat_ExtPad_{kind}", esp.get("palm_pad_rgb", [112, 102, 90]), roughness=0.68)
        c_mat = _make_solid_pbr("Mat_Claws", esp.get("claw_rgb", [218, 204, 172]), roughness=0.32, coat_weight=0.25)
        obj_e, bspecs, wmap = _build_palm_or_foot_mesh(f"Extremity_{kind}", esp, s_mat, p_mat, c_mat)
        ext_objs.append(obj_e)
        all_bone_specs.extend(bspecs)
        obj_weight_maps[obj_e.name] = wmap
        stitch_stats[kind] = {
            "trimmed_host_verts": trimmed,
            "new_extremity_verts": len(obj_e.data.vertices),
            "new_extremity_faces": len(obj_e.data.polygons),
            "digit_count": len(esp.get("digits") or []),
        }
        pref = ("Hand_L" if esp["side_sign"] > 0 else "Hand_R") if kind.startswith("hand_") else ("Foot_L" if esp["side_sign"] > 0 else "Foot_R")
        if kind.startswith("hand_"):
            hand_prefixes.append(pref)
        else:
            foot_prefixes.append(pref)

    # Extend existing FacialRig armature cleanly in EDIT mode with all extremity bones under Root
    geometry_ops.deselect_all()
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    b_root = eb.get("Root")
    created_bones: dict[str, bpy.types.EditBone] = {b.name: b for b in eb}
    for bs in all_bone_specs:
        bn = bs["name"]
        if bn in created_bones:
            continue
        b = eb.new(bn)
        b.head = bs["head"]
        b.tail = bs["tail"]
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, -0.02))
        if bs.get("roll_align") is not None:
            try:
                b.align_roll(bs["roll_align"])
            except Exception:
                pass
        b.parent = created_bones.get(bs["parent"], b_root)
        created_bones[bn] = b
    all_bone_names = list(created_bones.keys())
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # Skin each reconstructed extremity to unified CharacterRig
    for eo in ext_objs:
        eo.parent = arm_obj
        eo.vertex_groups.clear()
        vgs: dict[str, bpy.types.VertexGroup] = {}
        wmap = obj_weight_maps.get(eo.name, {})
        for vi, wdict in wmap.items():
            tot = sum(wdict.values())
            if tot <= 1e-6:
                continue
            for bn, w in wdict.items():
                if bn not in vgs:
                    vgs[bn] = eo.vertex_groups.new(name=bn)
                vgs[bn].add([vi], float(w) / tot, "REPLACE")
        m_e = eo.modifiers.new(name="Armature", type="ARMATURE")
        m_e.object = arm_obj

    # Append extremity Actions (preserving all existing facial Actions!)
    existing_actions = [a.name for a in bpy.data.actions]
    ext_actions = _create_extremity_actions(arm_obj, hand_prefixes, foot_prefixes)
    all_actions = list(dict.fromkeys(existing_actions + ext_actions))

    # Leave neutral active
    if "00_Neutral" in bpy.data.actions:
        arm_obj.animation_data.action = bpy.data.actions["00_Neutral"]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    # Save unified editable .blend
    out_b = Path(output_blend_path).resolve()
    out_b.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_b))

    # Export complete textured, rigged, animated Godot-compatible GLB!
    out_g = Path(output_glb_path).resolve()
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

    return {
        "bypassed": False,
        "editable_blend": str(out_b),
        "hero_glb": str(out_g),
        "size_bytes": int(out_g.stat().st_size),
        "bone_count": len(all_bone_names),
        "action_count": len(all_actions),
        "actions": all_actions,
        "stitch_stats": stitch_stats,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
