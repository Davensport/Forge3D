"""Generalized Transferable Component-First Builders for Blender 5.2 (D13 Phase 4 & 7).

STRICT RULE: Imports ONLY Python stdlib, `bpy`, `bmesh`, `mathutils`, and sibling
`forge3d_bridge` modules (zero third-party pip deps).

Dispatches strictly by generalized geometric/functional `capability_family` — ZERO
object-specific or benchmark-specific asset generators:
  - `hollow_container` / `cylindrical_assembly`
  - `timber_framework`
  - `pitched_roof_or_canopy` / `planar_structure`
  - `rotating_shaft_assembly`
  - `pivoting_crank_or_handle`
  - `suspended_container`
  - `flexible_connector`
  - `hinged_assembly` / `sliding_assembly`
  - `fasteners` / `surface_mounted_object`
  - `extract_and_repair` (universal fallback preserving original 2K/4K PBR UVs)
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

from . import component_first_ops as cfo
from . import fidelity_ops as fo
from . import geometry_ops
from . import modular_ops as mo


def _load_extended_mats(tlib: dict[str, dict[str, str]], prefix: str) -> dict[str, bpy.types.Material]:
    """Load master-harmonized PBR materials plus rope, fabric, glass, painted & organic fallbacks."""
    mats = fo._make_harmonized_mats(tlib, prefix)
    extras = [
        ("rope", (0.52, 0.42, 0.27, 1.0), 0.90, 0.0),
        ("fabric", (0.58, 0.54, 0.46, 1.0), 0.88, 0.0),
        ("painted", (0.34, 0.42, 0.50, 1.0), 0.48, 0.0),
        ("organic", (0.28, 0.36, 0.20, 1.0), 0.78, 0.0),
    ]
    for key, col_rgba, rough, met in extras:
        if key in mats:
            continue
        if key in tlib:
            mats[key] = mo._make_pbr_mat(f"{prefix}_{key}", col_rgba[:3], roughness=rough, metallic=met, tex_set=tlib[key])
        else:
            m = bpy.data.materials.new(name=f"{prefix}_{key}")
            nt = getattr(m, "node_tree", None)
            if nt is None:
                m.use_nodes = True
                nt = m.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = col_rgba
                bsdf.inputs["Roughness"].default_value = rough
                bsdf.inputs["Metallic"].default_value = met
            mats[key] = m
    if "glass" not in mats:
        m = bpy.data.materials.new(name=f"{prefix}_glass")
        nt = getattr(m, "node_tree", None)
        if nt is None:
            m.use_nodes = True
            nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.78, 0.88, 0.94, 0.38)
            bsdf.inputs["Roughness"].default_value = 0.08
            bsdf.inputs["Metallic"].default_value = 0.0
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = 0.85
            if "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = 0.38
        mats["glass"] = m
    return mats


def _pick_mat(mats: dict[str, bpy.types.Material], kind: str) -> bpy.types.Material:
    k = str(kind or "wood").lower()
    mapping = {
        "wood": "wood",
        "wood_dark": "wood_dark",
        "stone": "stone",
        "forged_iron": "iron",
        "brushed_steel": "steel",
        "brass_gold": "brass",
        "rope": "rope",
        "leather": "leather",
        "fabric": "fabric",
        "glass": "glass",
        "painted": "painted",
        "parchment": "parchment",
        "organic": "organic",
    }
    return mats.get(mapping.get(k, "wood"), mats["wood"])


def _apply_cyl_uv_z(bm: bmesh.types.BMesh, radius: float, height: float) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    circ = max(0.5, 2.0 * math.pi * max(radius, 0.05))
    h_s = max(0.2, height)
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            ang = (math.atan2(co.y, co.x) + math.pi) / (2.0 * math.pi)
            lp[uv_layer].uv = (ang * (circ / 0.85), co.z / h_s * max(1.0, h_s / 0.5))


def _build_hollow_container_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build a genuinely hollow cylindrical walled container (with staggered masonry courses for stone)."""
    mp = spec.get("measured_params") or {}
    cx, cy = [float(x) for x in (mp.get("center_xy") or [0.0, 0.0])]
    r_out = max(0.20, float(mp.get("outer_radius", 0.58)))
    r_in = max(0.12, min(r_out - 0.055, float(mp.get("inner_radius", r_out * 0.74))))
    z_bot = float(mp.get("z_bottom", -0.95))
    z_rim = float(mp.get("z_rim", z_bot + 0.72))
    h = max(0.18, z_rim - z_bot)
    mat_kind = str(spec.get("material_kind") or "stone").lower()
    mat = _pick_mat(mats, mat_kind)
    mat_dark = _pick_mat(mats, "stone" if mat_kind == "stone" else "wood_dark")

    bm = bmesh.new()
    segs = 40
    # Genuinely hollow continuous inner core + solid recessed floor (zero light leak!)
    floor_h = min(0.12, h * 0.16)
    prof = [
        (r_in * 0.99, floor_h),
        (r_in, h - 0.06),
        (r_in + 0.015, h - 0.03),
        (r_out - 0.018, h - 0.03),
        (r_out - 0.005, 0.0),
    ]
    rings = [
        [bm.verts.new((pr * math.cos(2 * math.pi * i / segs), pr * math.sin(2 * math.pi * i / segs), pz)) for i in range(segs)]
        for pr, pz in prof
    ]
    for si in range(len(rings) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((rings[si][i], rings[si][j], rings[si + 1][j], rings[si + 1][i]))
            f.material_index = 1 if si == 0 else 0
    bm.faces.new(list(rings[0])).material_index = 1
    bm.faces.new(list(reversed(rings[-1]))).material_index = 1

    if mat_kind == "stone":
        n_courses = max(4, min(7, int(round(h / 0.13))))
        course_h = (h - 0.065) / float(n_courses)
        for ci in range(n_courses):
            cz = (ci + 0.5) * course_h
            n_blk = 14 if r_out < 0.65 else 16
            ang_step = (2.0 * math.pi) / n_blk
            ang_off = (0.5 * ang_step) if (ci % 2 == 1) else 0.0
            for bi in range(n_blk):
                a = bi * ang_step + ang_off
                jh = ((ci * 31 + bi * 17) % 11 - 5) * 0.0022
                r_mid = 0.5 * (r_in + r_out) + 0.012 + jh
                blk_t = (r_out - r_in) + 0.022 + abs(jh) * 1.4
                blk_w = r_out * ang_step * 0.94
                mo._add_bm_box(
                    bm,
                    (r_mid * math.cos(a), r_mid * math.sin(a), cz),
                    (blk_t, blk_w, course_h * 0.92),
                    mat_idx=0,
                    bevel=min(0.014, course_h * 0.16),
                    rot_euler=(0.0, 0.0, a),
                )
        n_cap = 16
        cap_step = (2.0 * math.pi) / n_cap
        cap_r = 0.5 * (r_in + r_out) + 0.006
        cap_t = (r_out - r_in) + 0.056
        cap_h = 0.068
        for bi in range(n_cap):
            a = bi * cap_step
            mo._add_bm_box(
                bm,
                (cap_r * math.cos(a), cap_r * math.sin(a), h - cap_h * 0.48),
                (cap_t, (r_out + 0.025) * cap_step * 0.95, cap_h),
                mat_idx=0,
                bevel=0.014,
                rot_euler=(0.0, 0.0, a),
            )
    else:
        mo._add_bm_lathe_z(
            bm,
            [(r_in - 0.01, h - 0.05), (r_in - 0.01, h), (r_out + 0.015, h), (r_out + 0.015, h - 0.05)],
            segments=segs,
            mat_idx=0,
        )

    _apply_cyl_uv_z(bm, r_out, h)
    obj = cfo._build_single_mesh_obj(name, bm, [mat, mat_dark], col, smooth=False)
    return obj, (cx, cy, z_bot)


def _build_timber_framework_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build beveled structural support posts, top tie-beams & diagonal knee braces."""
    mp = spec.get("measured_params") or {}
    cx, cy = [float(x) for x in (mp.get("center_xy") or [0.0, 0.0])]
    posts_xy = mp.get("post_centers_xy") or [[cx - 0.52, cy], [cx + 0.52, cy]]
    pw = max(0.08, float(mp.get("post_width", 0.11)))
    pd = max(0.08, float(mp.get("post_depth", pw * 0.96)))
    z_bot = float(mp.get("z_bottom", -0.95))
    z_top = float(mp.get("z_top", 0.50))
    post_h = max(0.4, z_top - z_bot)
    mat = _pick_mat(mats, str(spec.get("material_kind") or "wood"))
    mat_d = _pick_mat(mats, "wood_dark")

    bm = bmesh.new()
    for px, py in posts_xy:
        lx, ly = float(px) - cx, float(py) - cy
        mo._add_bm_box(bm, (lx, ly, post_h * 0.5), (pw, pd, post_h), mat_idx=0, bevel=0.009)
        mo._add_bm_box(bm, (lx, ly, 0.035), (pw * 1.18, pd * 1.18, 0.07), mat_idx=1, bevel=0.008)
        brace_z = post_h - 0.16
        for sy in (-1.0, 1.0):
            mo._add_bm_box(
                bm,
                (lx, ly + sy * 0.17, brace_z),
                (pw * 0.72, 0.068, 0.36),
                mat_idx=1,
                bevel=0.006,
                rot_euler=(sy * math.radians(42.0), 0.0, 0.0),
            )
        mo._add_bm_box(bm, (lx, ly, post_h - 0.035), (pw * 1.08, 0.62, 0.075), mat_idx=0, bevel=0.008)

    if len(posts_xy) >= 2:
        span_x = abs(float(posts_xy[1][0]) - float(posts_xy[0][0])) + pw * 1.15
        mo._add_bm_box(bm, (0.0, 0.0, post_h - 0.04), (span_x, pd * 0.90, 0.08), mat_idx=1, bevel=0.007)

    fo._apply_planar_uv_bm(bm, uv_scale=1.6)
    obj = cfo._build_single_mesh_obj(name, bm, [mat, mat_d], col, smooth=False)
    return obj, (cx, cy, z_bot)


def _build_pitched_roof_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build a beveled gabled timber roof with rafters, ridge beam, fascia & overlapping shingle courses."""
    mp = spec.get("measured_params") or {}
    cx, cy = [float(x) for x in (mp.get("center_xy") or [0.0, 0.0])]
    eave_z = float(mp.get("eave_z", 0.35))
    ridge_z = max(eave_z + 0.25, float(mp.get("ridge_z", eave_z + 0.56)))
    span_x = max(0.70, float(mp.get("span_x", 1.50)))
    span_y = max(0.60, float(mp.get("span_y", 1.24)))
    rise = ridge_z - eave_z
    run = span_y * 0.5
    slope_len = math.hypot(run, rise)
    pitch = math.atan2(rise, run)

    mat_wood = _pick_mat(mats, str(spec.get("material_kind") or "wood"))
    mat_dark = _pick_mat(mats, "wood_dark")

    bm = bmesh.new()
    for sy in (-1.0, 1.0):
        my = sy * run * 0.5
        mz = rise * 0.5
        mo._add_bm_box(
            bm,
            (0.0, my, mz),
            (span_x, slope_len + 0.04, 0.042),
            mat_idx=1,
            bevel=0.005,
            rot_euler=(-sy * pitch, 0.0, 0.0),
        )
        n_rafters = 5
        for ri in range(n_rafters):
            rx = -span_x * 0.44 + (span_x * 0.88) * (ri / float(n_rafters - 1))
            mo._add_bm_box(
                bm,
                (rx, my, mz - 0.044),
                (0.056, slope_len + 0.02, 0.064),
                mat_idx=1,
                bevel=0.005,
                rot_euler=(-sy * pitch, 0.0, 0.0),
            )
        n_rows = 6
        shingle_h = (slope_len + 0.05) / float(n_rows)
        for row_i in range(n_rows):
            t_s = (row_i + 0.5) / float(n_rows)
            d_from_ridge = (1.0 - t_s) * slope_len
            n_sh = 11 if span_x > 1.2 else 9
            sh_w = span_x / float(n_sh)
            off_x = (0.5 * sh_w) if (row_i % 2 == 1) else 0.0
            for si in range(n_sh + 1):
                sx_c = -span_x * 0.5 + si * sh_w - off_x + sh_w * 0.5
                if sx_c < -span_x * 0.52 or sx_c > span_x * 0.52:
                    continue
                cw_i = min(sh_w * 0.94, (span_x * 0.52 - abs(sx_c)) * 2.0 + sh_w * 0.05)
                if cw_i < 0.035:
                    continue
                jitter = ((row_i * 19 + si * 13) % 9 - 4) * 0.0018
                ny = sy * math.sin(pitch)
                nz = math.cos(pitch)
                py_s = sy * d_from_ridge * math.cos(pitch) + ny * (0.034 + jitter)
                pz_s = rise - d_from_ridge * math.sin(pitch) + nz * (0.034 + jitter)
                mo._add_bm_box(
                    bm,
                    (sx_c, py_s, pz_s),
                    (cw_i, shingle_h * 1.16, 0.024),
                    mat_idx=0,
                    bevel=0.004,
                    rot_euler=(-sy * (pitch - math.radians(3.2)), 0.0, 0.0),
                )

    mo._add_bm_box(bm, (0.0, 0.0, rise + 0.046), (span_x + 0.04, 0.135, 0.068), mat_idx=1, bevel=0.012)
    for sx in (-1.0, 1.0):
        gx = sx * (span_x * 0.41)
        mo._add_bm_box(bm, (gx, 0.0, 0.015), (0.072, span_y * 0.86, 0.068), mat_idx=1, bevel=0.006)
        mo._add_bm_box(bm, (gx, 0.0, rise * 0.45), (0.070, 0.068, rise * 0.90), mat_idx=1, bevel=0.006)

    fo._apply_planar_uv_bm(bm, uv_scale=1.5)
    obj = cfo._build_single_mesh_obj(name, bm, [mat_wood, mat_dark], col, smooth=False)
    return obj, (cx, cy, eave_z)


def _build_rotating_shaft_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build coaxial turned horizontal drum/spindle with iron end ferrules and coiled rope wrap."""
    mp = spec.get("measured_params") or {}
    cx, cy, cz = [float(x) for x in (mp.get("center_xyz") or [0.0, 0.0, 0.08])]
    radius = max(0.036, float(mp.get("radius", 0.062)))
    length = max(0.60, float(mp.get("length", 1.18)))
    drum_r = max(radius * 1.18, float(mp.get("drum_radius", radius * 1.38)))
    drum_len = max(0.22, min(length * 0.58, float(mp.get("drum_length", 0.42))))

    mat_wood = _pick_mat(mats, str(spec.get("material_kind") or "wood"))
    mat_iron = _pick_mat(mats, "forged_iron")
    mat_rope = _pick_mat(mats, "rope")

    bm = bmesh.new()
    mo._add_bm_cyl(bm, (0.0, 0.0, 0.0), radius, radius, length, segments=28, axis="X", mat_idx=0)
    mo._add_bm_cyl(bm, (0.0, 0.0, 0.0), radius * 1.14, radius * 1.14, drum_len, segments=28, axis="X", mat_idx=0)
    for sx in (-1.0, 1.0):
        mo._add_bm_cyl(bm, (sx * (length * 0.42), 0.0, 0.0), radius * 1.24, radius * 1.24, 0.055, segments=24, axis="X", mat_idx=1)
        mo._add_bm_cyl(bm, (sx * (drum_len * 0.50), 0.0, 0.0), radius * 1.32, radius * 1.32, 0.026, segments=24, axis="X", mat_idx=1)

    if mp.get("has_rope_coil", True):
        n_turns = 8
        steps = n_turns * 18
        tube_r = max(0.012, (drum_r - radius) * 0.55)
        wrap_r = radius * 1.14 + tube_r * 0.72
        prof_segs = 8
        prev_ring = None
        for i in range(steps + 1):
            t = i / float(steps)
            ang = t * n_turns * 2.0 * math.pi
            xx = -drum_len * 0.42 + t * (drum_len * 0.84)
            cy_c = wrap_r * math.cos(ang)
            cz_c = wrap_r * math.sin(ang)
            radial = Vector((0.0, math.cos(ang), math.sin(ang)))
            axial = Vector((1.0, 0.0, 0.0))
            ring = [
                bm.verts.new(Vector((xx, cy_c, cz_c)) + radial * (math.cos(2 * math.pi * k / prof_segs) * tube_r) + axial * (math.sin(2 * math.pi * k / prof_segs) * tube_r))
                for k in range(prof_segs)
            ]
            if prev_ring is not None:
                for k in range(prof_segs):
                    k2 = (k + 1) % prof_segs
                    bm.faces.new((prev_ring[k], prev_ring[k2], ring[k2], ring[k])).material_index = 2
            prev_ring = ring

    fo._apply_planar_uv_bm(bm, uv_scale=2.4)
    obj = cfo._build_single_mesh_obj(name, bm, [mat_wood, mat_iron, mat_rope], col, smooth=True)
    return obj, (cx, cy, cz)


def _build_pivoting_crank_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build coaxial forged-iron crank hub, offset arm & turned wooden grip handle."""
    mp = spec.get("measured_params") or {}
    px, py, pz = [float(x) for x in (mp.get("pivot_xyz") or [0.62, 0.0, 0.08])]
    sx = float(mp.get("side_sign_x", 1.0))
    stub_len = max(0.06, float(mp.get("shaft_stub_len", 0.09)))
    arm_len = max(0.14, float(mp.get("arm_length", 0.26)))
    grip_len = max(0.11, float(mp.get("grip_length", 0.16)))

    mat_iron = _pick_mat(mats, "forged_iron")
    mat_wood = _pick_mat(mats, "wood")

    bm = bmesh.new()
    mo._add_bm_cyl(bm, (sx * stub_len * 0.5, 0.0, 0.0), 0.028, 0.028, stub_len + 0.02, segments=20, axis="X", mat_idx=0)
    mo._add_bm_cyl(bm, (sx * stub_len, 0.0, 0.0), 0.044, 0.044, 0.032, segments=24, axis="X", mat_idx=0)
    mo._add_bm_box(bm, (sx * (stub_len + 0.012), 0.0, -arm_len * 0.5), (0.024, 0.048, arm_len + 0.055), mat_idx=0, bevel=0.006)
    mo._add_bm_cyl(bm, (sx * (stub_len + 0.02 + grip_len * 0.5), 0.0, -arm_len), 0.016, 0.016, grip_len + 0.04, segments=16, axis="X", mat_idx=0)
    mo._add_bm_cyl(bm, (sx * (stub_len + 0.03 + grip_len * 0.5), 0.0, -arm_len), 0.032, 0.028, grip_len * 0.88, segments=24, axis="X", mat_idx=1)

    fo._apply_planar_uv_bm(bm, uv_scale=2.8)
    obj = cfo._build_single_mesh_obj(name, bm, [mat_iron, mat_wood], col, smooth=True)
    return obj, (px, py, pz)


def _build_suspended_container_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build genuinely hollow tapered staved vessel with iron bands & arched bail handle.

    Local origin `(0, 0, 0)` sits strictly at the top bail apex so rope attachment & vertical motion stay exact!
    """
    mp = spec.get("measured_params") or {}
    cx, cy = [float(x) for x in (mp.get("center_xy") or [0.0, 0.0])]
    r_top = max(0.08, float(mp.get("r_top", 0.145)))
    r_bot = max(0.06, float(mp.get("r_bottom", r_top * 0.78)))
    h = max(0.15, float(mp.get("height", 0.23)))
    bail_top_z = float(mp.get("bail_top_z", -0.02))
    z_bot = float(mp.get("z_bottom", bail_top_z - h - r_top * 0.72))
    wall_t = max(0.012, float(mp.get("wall_thickness", r_top * 0.11)))
    mat_wood = _pick_mat(mats, str(spec.get("material_kind") or "wood"))
    mat_iron = _pick_mat(mats, "forged_iron")

    z_rim_l = (z_bot + h) - bail_top_z
    z_bot_l = z_bot - bail_top_z

    bm = bmesh.new()
    segs = 28
    prof = [
        (r_bot * 0.98, z_bot_l),
        (r_bot, z_bot_l + 0.008),
        (r_top, z_rim_l),
        (r_top - wall_t, z_rim_l),
        (r_bot - wall_t, z_bot_l + wall_t * 1.4),
    ]
    rings = [
        [bm.verts.new((pr * math.cos(2 * math.pi * i / segs), pr * math.sin(2 * math.pi * i / segs), pz)) for i in range(segs)]
        for pr, pz in prof
    ]
    for si in range(len(rings) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((rings[si][i], rings[si][j], rings[si + 1][j], rings[si + 1][i])).material_index = 0
    bm.faces.new(list(reversed(rings[0]))).material_index = 0
    bm.faces.new(list(rings[-1])).material_index = 0

    for t_b in (0.24, 0.78):
        zb = z_bot_l + t_b * h
        rb = r_bot + t_b * (r_top - r_bot) + 0.005
        r_in_b, r_out_b, bh = rb - 0.006, rb + 0.006, 0.024
        b_prof = [(r_in_b, zb - bh * 0.5), (r_out_b, zb - bh * 0.5), (r_out_b, zb + bh * 0.5), (r_in_b, zb + bh * 0.5)]
        br = [
            [bm.verts.new((pr * math.cos(2 * math.pi * i / segs), pr * math.sin(2 * math.pi * i / segs), pz)) for i in range(segs)]
            for pr, pz in b_prof
        ]
        for si in range(4):
            sn = (si + 1) % 4
            for i in range(segs):
                j = (i + 1) % segs
                bm.faces.new((br[si][i], br[si][j], br[sn][j], br[sn][i])).material_index = 1

    arch_r_x = r_top + 0.008
    arch_r_z = abs(z_rim_l)
    for sx in (-1.0, 1.0):
        mo._add_bm_box(bm, (sx * (r_top + 0.006), 0.0, z_rim_l + 0.008), (0.014, 0.028, 0.044), mat_idx=1, bevel=0.003)
    arch_steps = 18
    p_segs = 8
    tube_r = 0.0075
    prev_r = None
    for i in range(arch_steps + 1):
        ang = math.pi * (i / float(arch_steps))
        ax_p = arch_r_x * math.cos(ang)
        az_p = z_rim_l + arch_r_z * math.sin(ang)
        n_dir = Vector((math.cos(ang), 0.0, math.sin(ang))).normalized()
        y_dir = Vector((0.0, 1.0, 0.0))
        ring = [
            bm.verts.new(Vector((ax_p, 0.0, az_p)) + n_dir * (math.cos(2 * math.pi * k / p_segs) * tube_r) + y_dir * (math.sin(2 * math.pi * k / p_segs) * tube_r))
            for k in range(p_segs)
        ]
        if prev_r is not None:
            for k in range(p_segs):
                k2 = (k + 1) % p_segs
                bm.faces.new((prev_r[k], prev_r[k2], ring[k2], ring[k])).material_index = 1
        prev_r = ring

    _apply_cyl_uv_z(bm, r_top, h)
    obj = cfo._build_single_mesh_obj(name, bm, [mat_wood, mat_iron], col, smooth=True)
    return obj, (cx, cy, bail_top_z)


def _build_flexible_connector_obj(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    """Build clean vertical 3-strand twisted rope anchored at `anchor_top` `(0,0,0)` along `-Z`."""
    mp = spec.get("measured_params") or {}
    at = [float(x) for x in (mp.get("anchor_top") or [0.0, 0.0, 0.0])]
    ab = [float(x) for x in (mp.get("anchor_bottom") or [at[0], at[1], at[2] - 0.35])]
    length = max(0.06, float(mp.get("length", abs(at[2] - ab[2]))))
    rad = max(0.009, float(mp.get("radius", 0.015)))
    strands = max(2, min(4, int(mp.get("strands", 3))))
    mat_rope = _pick_mat(mats, str(spec.get("material_kind") or "rope"))

    bm = bmesh.new()
    steps = max(20, int(length * 80))
    p_segs = 6
    s_rad = rad * 0.56
    orbit_r = rad * 0.44
    turns = max(3.0, length * 9.0)
    for si in range(strands):
        phase = (2.0 * math.pi * si) / strands
        prev_r = None
        for i in range(steps + 1):
            t = i / float(steps)
            zz = -t * length
            ang = phase + t * turns * 2.0 * math.pi
            center = Vector((orbit_r * math.cos(ang), orbit_r * math.sin(ang), zz))
            d1 = Vector((math.cos(ang), math.sin(ang), 0.0))
            d2 = Vector((-math.sin(ang), math.cos(ang), 0.0))
            ring = [
                bm.verts.new(center + d1 * (math.cos(2 * math.pi * k / p_segs) * s_rad) + d2 * (math.sin(2 * math.pi * k / p_segs) * s_rad))
                for k in range(p_segs)
            ]
            if prev_r is not None:
                for k in range(p_segs):
                    k2 = (k + 1) % p_segs
                    bm.faces.new((prev_r[k], prev_r[k2], ring[k2], ring[k])).material_index = 0
            prev_r = ring

    fo._apply_planar_uv_bm(bm, uv_scale=6.0)
    obj = cfo._build_single_mesh_obj(name, bm, [mat_rope], col, smooth=True)
    return obj, (at[0], at[1], at[2])


def _build_fastener_instances(
    name: str,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
    parent: bpy.types.Object,
    parent_world_loc: tuple[float, float, float] | None = None,
) -> list[bpy.types.Object]:
    """Create ONE shared forged-iron mounting bracket mesh and instance it at structural junctions."""
    mp = spec.get("measured_params") or {}
    posts_xy = mp.get("post_centers_xy") or [[-0.52, 0.0], [0.52, 0.0]]
    pw = max(0.08, float(mp.get("post_width", 0.11)))
    pd = max(0.08, float(mp.get("post_depth", pw * 0.96)))
    mount_zs = [float(z) for z in (mp.get("mount_zs") or [-0.25, 0.08])]
    mat_iron = _pick_mat(mats, "forged_iron")

    bm = bmesh.new()
    mo._add_bm_box(bm, (0.0, 0.0, 0.0), (pw * 1.12, pd * 1.16, 0.068), mat_idx=0, bevel=0.005)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            mo._add_bm_box(bm, (sx * pw * 0.56, sy * pd * 0.34, 0.0), (0.014, 0.016, 0.016), mat_idx=0, bevel=0.003)
    fo._apply_planar_uv_bm(bm, uv_scale=4.0)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(f"Mesh_{name}_Shared")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat_iron)

    parent_loc = Vector(parent_world_loc) if parent_world_loc is not None else parent.matrix_world.translation.copy()
    objs: list[bpy.types.Object] = []
    idx = 1
    for px, py in posts_xy:
        for mz in mount_zs:
            o = bpy.data.objects.new(f"{name}_{idx:02d}", me)
            col.objects.link(o)
            local_p = Vector((float(px), float(py), mz)) - parent_loc
            cfo._parent_keep_local(o, parent, (local_p.x, local_p.y, local_p.z))
            objs.append(o)
            idx += 1
    return objs


def _extract_scaffold_region_obj(
    name: str,
    master_src: bpy.types.Object,
    spec: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float]]:
    bmin = Vector(spec.get("bounds_min_blender") or [-1, -1, -1])
    bmax = Vector(spec.get("bounds_max_blender") or [1, 1, 1])
    pad = Vector((0.02, 0.02, 0.02))
    lo, hi = bmin - pad, bmax + pad

    def _keep(f: bmesh.types.BMFace) -> bool:
        c = f.calc_center_median()
        return lo.x <= c.x <= hi.x and lo.y <= c.y <= hi.y and lo.z <= c.z <= hi.z

    cap_mat = _pick_mat(mats, str(spec.get("material_kind") or "wood"))
    obj, _tris = fo._extract_zone_object(
        master_src,
        name,
        _keep,
        cap_mat=cap_mat,
        keep_largest_only=False,
        min_island_faces=18,
        collection=col,
    )
    piv = (spec.get("joint") or {}).get("pivot_blender") or [0.0, 0.0, 0.0]
    p_vec = Vector((float(piv[0]), float(piv[1]), float(piv[2])))
    for v in obj.data.vertices:
        v.co -= p_vec
    obj.data.update()
    return obj, (p_vec.x, p_vec.y, p_vec.z)


def _shift_obj_pivot(obj: bpy.types.Object, pivot_world: Vector) -> tuple[float, float, float]:
    for v in obj.data.vertices:
        v.co -= pivot_world
    obj.data.update()
    return (float(pivot_world.x), float(pivot_world.y), float(pivot_world.z))


def _extract_donor_landmarks(specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Gather shared 3D-scaffold landmarks across capability specs for clean gap-free partitioning."""
    lm: dict[str, Any] = {
        "cx": 0.0, "cy": 0.0, "z_bottom": -1.0, "z_rim": -0.35, "outer_r": 0.58, "inner_r": 0.42,
        "post_x": 0.52, "post_w": 0.12, "eave_z": 0.35, "ridge_z": 0.95,
        "shaft_z": 0.05, "drum_r": 0.09, "crank_side": 1.0,
        "has_susp": False, "susp_r_top": 0.16, "susp_z_bot": -0.40, "susp_bail_z": -0.05,
    }
    for sp in specs:
        cap = str(sp.get("capability_family") or "")
        mp = sp.get("measured_params") or {}
        if cap in ("hollow_container", "cylindrical_assembly"):
            cxy = mp.get("center_xy") or [0.0, 0.0]
            lm["cx"], lm["cy"] = float(cxy[0]), float(cxy[1])
            lm["z_bottom"] = float(mp.get("z_bottom", lm["z_bottom"]))
            lm["z_rim"] = float(mp.get("z_rim", lm["z_rim"]))
            lm["outer_r"] = float(mp.get("outer_radius", lm["outer_r"]))
            lm["inner_r"] = float(mp.get("inner_radius", lm["inner_r"]))
        elif cap == "timber_framework":
            lm["post_x"] = float(mp.get("post_x_abs", lm["post_x"]))
            lm["post_w"] = float(mp.get("post_width", lm["post_w"]))
            lm["shaft_z"] = float(mp.get("shaft_z", lm["shaft_z"]))
        elif cap == "pitched_roof_or_canopy":
            lm["eave_z"] = float(mp.get("eave_z", lm["eave_z"]))
            lm["ridge_z"] = float(mp.get("ridge_z", lm["ridge_z"]))
        elif cap == "rotating_shaft_assembly":
            cxyz = mp.get("center_xyz") or [lm["cx"], lm["cy"], lm["shaft_z"]]
            lm["shaft_z"] = float(cxyz[2])
            lm["drum_r"] = float(mp.get("drum_radius", lm["drum_r"]))
        elif cap == "pivoting_crank_or_handle":
            lm["crank_side"] = float(mp.get("side_sign_x", lm["crank_side"]))
        elif cap == "suspended_container":
            lm["has_susp"] = True
            lm["susp_r_top"] = float(mp.get("r_top", lm["susp_r_top"]))
            lm["susp_z_bot"] = float(mp.get("z_bottom", lm["susp_z_bot"]))
            lm["susp_bail_z"] = float(mp.get("bail_top_z", lm["susp_bail_z"]))
    return lm


def _build_fidelity_first_component(
    obj_name: str,
    cap: str,
    sp: dict[str, Any],
    master_src: bpy.types.Object,
    lm: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> tuple[bpy.types.Object, tuple[float, float, float], dict[str, Any]]:
    """Preserve sculpted AI donor geometry & 2K/4K PBR textures per capability zone.

    Falls back to the matching procedural builder ONLY for `flexible_connector` (avoids
    stray thin horizontal AI filaments) or when a donor zone contains < 30 triangles.
    """
    cx, cy = lm["cx"], lm["cy"]
    z_bot, z_rim, eave_z = lm["z_bottom"], lm["z_rim"], lm["eave_z"]
    post_x, post_w = lm["post_x"], lm["post_w"]
    shaft_z, drum_r = lm["shaft_z"], lm["drum_r"]
    crank_side = lm["crank_side"]
    inner_r = lm["inner_r"]
    cap_mat = _pick_mat(mats, str(sp.get("material_kind") or "wood"))

    # Flexible connector: build clean braided vertical rope using master-harmonized rope PBR
    if cap == "flexible_connector":
        obj, wloc = _build_flexible_connector_obj(obj_name, sp, mats, col)
        return obj, wloc, {
            "geometry_source": "procedural_clean_connector",
            "texture_source": "master_harmonized_rope_pbr",
            "reason": "Avoids thin stray horizontal filaments common in AI-generated cords/ropes.",
        }

    keep_fn = None
    bisect_planes: list[tuple[Vector, Vector]] = []
    pivot_world = Vector((cx, cy, z_bot))
    keep_largest = False
    min_isl = 16

    if cap in ("hollow_container", "cylindrical_assembly"):
        bisect_planes = [(Vector((0.0, 0.0, z_rim + 0.015)), Vector((0.0, 0.0, 1.0)))]
        susp_cut_r = lm["susp_r_top"] * 1.18
        susp_cut_z = lm["susp_z_bot"] - 0.03
        has_susp = bool(lm["has_susp"])

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            if c.z > z_rim + 0.015:
                return False
            if has_susp and c.z >= susp_cut_z:
                if math.hypot(c.x - cx, c.y - cy) <= susp_cut_r:
                    return False
            return True

        pivot_world = Vector((cx, cy, z_bot))
        min_isl = 24
    elif cap == "timber_framework":
        x_in = max(inner_r * 0.85, post_x - post_w * 0.90)
        x_out = post_x + post_w * 0.85
        bisect_planes = [
            (Vector((0.0, 0.0, z_rim - 0.008)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 0.0, eave_z + 0.015)), Vector((0.0, 0.0, 1.0))),
            (Vector((cx - x_in, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
            (Vector((cx + x_in, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
            (Vector((cx - x_out, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
            (Vector((cx + x_out, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
        ]

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            if not (z_rim - 0.008 <= c.z <= eave_z + 0.015):
                return False
            ax = abs(c.x - cx)
            return x_in <= ax <= x_out

        pivot_world = Vector((cx, cy, z_bot))
        min_isl = 18
    elif cap in ("pitched_roof_or_canopy", "planar_structure"):
        bisect_planes = [(Vector((0.0, 0.0, eave_z - 0.015)), Vector((0.0, 0.0, 1.0)))]

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            return f.calc_center_median().z >= eave_z - 0.015

        pivot_world = Vector((cx, cy, eave_z))
        min_isl = 24
    elif cap == "rotating_shaft_assembly":
        x_lim = max(0.20, post_x - post_w * 0.45)
        r_lim = max(0.09, drum_r * 1.52)
        z_floor = max(z_rim + 0.08, shaft_z - r_lim * 0.88)
        bisect_planes = [
            (Vector((cx - x_lim, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
            (Vector((cx + x_lim, 0.0, 0.0)), Vector((1.0, 0.0, 0.0))),
        ]

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            if abs(c.x - cx) > x_lim:
                return False
            if c.z < z_floor:
                return False
            return math.hypot(c.y - cy, c.z - shaft_z) <= r_lim

        pivot_world = Vector((cx, cy, shaft_z))
        min_isl = 12
    elif cap == "pivoting_crank_or_handle":
        x_cut = post_x + post_w * 0.72
        bisect_planes = [(Vector((cx + crank_side * x_cut, 0.0, 0.0)), Vector((1.0, 0.0, 0.0)))]

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            return (crank_side * (c.x - cx) >= x_cut) and (z_rim - 0.03 <= c.z <= eave_z)

        # Coaxial with rotating shaft so shaft + crank spin smoothly together!
        pivot_world = Vector((cx, cy, shaft_z))
        keep_largest = True
    elif cap == "suspended_container":
        r_lim = min(inner_r * 0.80, max(0.14, lm["susp_r_top"] * 1.45))
        z_lo = max(z_bot + 0.14, lm["susp_z_bot"] - 0.08)
        z_hi = shaft_z - drum_r * 1.05

        def keep_fn(f: bmesh.types.BMFace) -> bool:
            c = f.calc_center_median()
            if not (z_lo <= c.z <= z_hi):
                return False
            return math.hypot(c.x - cx, c.y - cy) <= r_lim

        pivot_world = Vector((cx, cy, lm["susp_bail_z"]))
        keep_largest = True
    else:
        obj, wloc = _extract_scaffold_region_obj(obj_name, master_src, sp, mats, col)
        return obj, wloc, {
            "geometry_source": "extracted_ai_donor",
            "texture_source": "original_donor_pbr",
        }

    obj, tris = fo._extract_zone_object(
        master_src,
        obj_name,
        keep_fn,
        bisect_planes=bisect_planes,
        cap_mat=cap_mat,
        keep_largest_only=keep_largest,
        min_island_faces=min_isl,
        collection=col,
    )
    if tris >= 30:
        wloc = _shift_obj_pivot(obj, pivot_world)
        return obj, wloc, {
            "geometry_source": "extracted_ai_donor",
            "texture_source": "original_donor_pbr",
            "triangles": int(tris),
        }

    # Missing-part safety fallback: ONLY rebuild this missing component procedurally
    bpy.data.objects.remove(obj, do_unlink=True)
    if cap in ("hollow_container", "cylindrical_assembly"):
        fb, wloc = _build_hollow_container_obj(obj_name, sp, mats, col)
    elif cap == "timber_framework":
        fb, wloc = _build_timber_framework_obj(obj_name, sp, mats, col)
    elif cap == "pitched_roof_or_canopy":
        fb, wloc = _build_pitched_roof_obj(obj_name, sp, mats, col)
    elif cap == "rotating_shaft_assembly":
        fb, wloc = _build_rotating_shaft_obj(obj_name, sp, mats, col)
    elif cap == "pivoting_crank_or_handle":
        fb, wloc = _build_pivoting_crank_obj(obj_name, sp, mats, col)
    elif cap == "suspended_container":
        fb, wloc = _build_suspended_container_obj(obj_name, sp, mats, col)
    else:
        fb, wloc = _extract_scaffold_region_obj(obj_name, master_src, sp, mats, col)
    return fb, wloc, {
        "geometry_source": "fallback_procedural_missing_donor",
        "texture_source": "master_harmonized_pbr",
        "reason": f"Donor zone yielded only {tris} triangles (<30).",
    }


def reconstruct_universal_component_assembly(
    source_glb_path: str,
    output_glb_path: str,
    output_blend_path: str = "",
    *,
    asset_name: str = "Asset",
    universal_components: list[dict[str, Any]] | None = None,
    linked_motion_drivers: list[dict[str, Any]] | None = None,
    texture_library_dir: str = "",
    detail_level: str = "detailed",
    reconstruction_mode: str = "fidelity_first_hybrid",
    empty_parent_glb_path: str = "",
    isolated_components_dir: str = "",
) -> dict[str, Any]:
    """Build a genuine hierarchical modular asset purely from transferable capability specs.

    Modes:
      - `fidelity_first_hybrid` (default): preserves sculpted AI donor geometry, UV0 & 2K/4K PBR
        textures via generalized zone partitioning; rebuilds only thin flexible connectors or
        missing donor zones.
      - `procedural_precision`: replaces all parts with clean procedural capability builders.
    """
    t0 = time.perf_counter()
    geometry_ops.reset_scene()
    specs = list(universal_components or [])
    if not specs:
        raise ValueError("universal_components list is empty.")

    eff_mode = str(reconstruction_mode or "fidelity_first_hybrid").strip().lower()
    if eff_mode not in ("fidelity_first_hybrid", "procedural_precision"):
        eff_mode = "fidelity_first_hybrid"

    col = mo._make_collection(f"Forge3D_Universal_{asset_name}")
    tlib = mo._load_tex_manifest(texture_library_dir)
    mats = _load_extended_mats(tlib, f"Mat_{asset_name}")

    master_src, _ = fo._import_source_glb_preserving_materials(source_glb_path)
    orig_tris = fo._count_tris(master_src)
    landmarks = _extract_donor_landmarks(specs)

    built_objs: dict[str, list[bpy.types.Object]] = {}
    root_objs: dict[str, bpy.types.Object] = {}
    world_locs: dict[str, tuple[float, float, float]] = {}
    all_export_objs: list[bpy.types.Object] = []
    node_map: dict[str, dict[str, Any]] = {}
    component_provenance: dict[str, dict[str, Any]] = {}
    preserved_ai_tris = 0
    procedural_tris = 0

    for sp in specs:
        key = str(sp["key"])
        cap = str(sp.get("capability_family") or "extract_and_repair")
        obj_name = f"{asset_name}_{key.title()}"
        if cap == "fasteners":
            if eff_mode == "fidelity_first_hybrid":
                component_provenance[key] = {
                    "capability_family": cap,
                    "geometry_source": "preserved_on_donor_parent",
                    "texture_source": "original_donor_pbr",
                    "skipped_duplicate_procedural": True,
                }
            continue

        if eff_mode == "fidelity_first_hybrid":
            obj, wloc, prov = _build_fidelity_first_component(obj_name, cap, sp, master_src, landmarks, mats, col)
        else:
            if cap in ("hollow_container", "cylindrical_assembly"):
                obj, wloc = _build_hollow_container_obj(obj_name, sp, mats, col)
            elif cap == "timber_framework":
                obj, wloc = _build_timber_framework_obj(obj_name, sp, mats, col)
            elif cap == "pitched_roof_or_canopy":
                obj, wloc = _build_pitched_roof_obj(obj_name, sp, mats, col)
            elif cap == "rotating_shaft_assembly":
                obj, wloc = _build_rotating_shaft_obj(obj_name, sp, mats, col)
            elif cap == "pivoting_crank_or_handle":
                obj, wloc = _build_pivoting_crank_obj(obj_name, sp, mats, col)
            elif cap == "suspended_container":
                obj, wloc = _build_suspended_container_obj(obj_name, sp, mats, col)
            elif cap == "flexible_connector":
                obj, wloc = _build_flexible_connector_obj(obj_name, sp, mats, col)
            else:
                obj, wloc = _extract_scaffold_region_obj(obj_name, master_src, sp, mats, col)
            prov = {
                "geometry_source": "procedural_precision" if cap != "extract_and_repair" else "extracted_ai_donor",
                "texture_source": "master_harmonized_pbr" if cap != "extract_and_repair" else "original_donor_pbr",
            }

        t_cnt = fo._count_tris(obj)
        prov["capability_family"] = cap
        prov["triangles"] = int(t_cnt)
        component_provenance[key] = prov
        if prov["geometry_source"] == "extracted_ai_donor":
            preserved_ai_tris += int(t_cnt)
        else:
            procedural_tris += int(t_cnt)

        joint = sp.get("joint") or {}
        obj["forge3d_capability"] = cap
        obj["forge3d_component_key"] = key
        obj["forge3d_joint_kind"] = str(joint.get("joint_kind", "fixed"))
        obj["forge3d_axis"] = list(joint.get("axis_blender") or [1.0, 0.0, 0.0])
        obj["forge3d_limits"] = [float(joint.get("min_limit", 0.0)), float(joint.get("max_limit", 0.0))]
        obj["forge3d_continuous"] = bool(joint.get("continuous_rotation", False))
        if joint.get("linked_drivers"):
            obj["forge3d_linked_drivers_json"] = json.dumps(joint["linked_drivers"])

        root_objs[key] = obj
        built_objs[key] = [obj]
        world_locs[key] = wloc
        all_export_objs.append(obj)

    bpy.data.objects.remove(master_src, do_unlink=True)

    root_key = next((sp["key"] for sp in specs if not sp.get("parent_key") and sp["key"] in root_objs), next(iter(root_objs.keys())))
    root_objs[root_key].location = Vector(world_locs[root_key])

    for sp in specs:
        key = str(sp["key"])
        if key not in root_objs or key == root_key:
            continue
        pk = str(sp.get("parent_key") or root_key)
        p_obj = root_objs.get(pk) or root_objs[root_key]
        p_wloc = Vector(world_locs.get(pk, world_locs[root_key]))
        c_wloc = Vector(world_locs[key])
        rel = c_wloc - p_wloc
        cfo._parent_keep_local(root_objs[key], p_obj, (rel.x, rel.y, rel.z))
        sock = cfo._make_empty_group(f"Socket_{key}", (rel.x, rel.y, rel.z), parent=p_obj, collection=col)
        all_export_objs.append(sock)

    if eff_mode != "fidelity_first_hybrid":
        for sp in specs:
            if str(sp.get("capability_family")) != "fasteners":
                continue
            key = str(sp["key"])
            pk = str(sp.get("parent_key") or root_key)
            p_obj = root_objs.get(pk) or root_objs[root_key]
            f_objs = _build_fastener_instances(
                f"{asset_name}_{key.title()}",
                sp,
                mats,
                col,
                p_obj,
                parent_world_loc=world_locs.get(pk, world_locs[root_key]),
            )
            ft = sum(fo._count_tris(fo_obj) for fo_obj in f_objs)
            procedural_tris += int(ft)
            component_provenance[key] = {
                "capability_family": "fasteners",
                "geometry_source": "procedural_instanced",
                "texture_source": "master_harmonized_pbr",
                "triangles": int(ft),
            }
            built_objs[key] = f_objs
            all_export_objs.extend(f_objs)

    bpy.context.view_layer.update()

    static_caps = {"hollow_container", "cylindrical_assembly", "timber_framework", "pitched_roof_or_canopy", "planar_structure", "fasteners"}
    if empty_parent_glb_path:
        ep = Path(empty_parent_glb_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        geometry_ops.deselect_all()
        for sp in specs:
            if str(sp.get("capability_family")) in static_caps:
                for o in built_objs.get(str(sp["key"]), []):
                    o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(ep),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_extras=True,
        )

    iso_dir = Path(isolated_components_dir).resolve() if isolated_components_dir else None
    if iso_dir is not None:
        iso_dir.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        key = str(sp["key"])
        objs_k = built_objs.get(key) or []
        if not objs_k:
            continue
        iso_glb_str = ""
        if iso_dir is not None:
            iso_p = iso_dir / f"{key}.glb"
            geometry_ops.deselect_all()
            for o in objs_k:
                o.select_set(True)
            bpy.ops.export_scene.gltf(
                filepath=str(iso_p),
                export_format="GLB",
                use_selection=True,
                export_yup=True,
                export_texcoords=True,
                export_normals=True,
                export_tangents=True,
                export_materials="EXPORT",
                export_extras=True,
            )
            iso_glb_str = str(iso_p)

        verts_k = sum(len(o.data.vertices) for o in objs_k if o.type == "MESH")
        tris_k = sum(fo._count_tris(o) for o in objs_k if o.type == "MESH")
        pts = [o.matrix_world @ Vector(c) for o in objs_k if o.type == "MESH" for c in o.bound_box]
        bmin_k = [round(min(p.x for p in pts), 5), round(min(p.y for p in pts), 5), round(min(p.z for p in pts), 5)] if pts else []
        bmax_k = [round(max(p.x for p in pts), 5), round(max(p.y for p in pts), 5), round(max(p.z for p in pts), 5)] if pts else []
        node_map[key] = {
            "glb_node_names": [o.name for o in objs_k],
            "mesh_datablock_name": objs_k[0].data.name if objs_k[0].type == "MESH" else "",
            "vertex_count": verts_k,
            "triangle_count": tris_k,
            "bounds_min_blender": bmin_k,
            "bounds_max_blender": bmax_k,
            "isolated_glb_path": iso_glb_str,
        }

    mesh_objs = [o for o in all_export_objs if o.type == "MESH"]
    rendered_tris = sum(fo._count_tris(o) for o in mesh_objs)
    seen_me: set[str] = set()
    unique_tris = 0
    for o in mesh_objs:
        if o.data.name not in seen_me:
            seen_me.add(o.data.name)
            unique_tris += fo._count_tris(o)

    ret_pct = round(100.0 * preserved_ai_tris / max(1, orig_tris), 1)
    exp = mo._export_modular_scene(output_glb_path, output_blend_path, objs_to_export=all_export_objs)
    return {
        **exp,
        "reconstruction_profile": f"universal_{eff_mode}",
        "reconstruction_mode": eff_mode,
        "detail_level": detail_level,
        "original_triangles": int(orig_tris),
        "preserved_original_triangles": int(preserved_ai_tris),
        "procedural_triangles": int(procedural_tris),
        "geometry_retention_pct": float(ret_pct),
        "unique_triangles": int(unique_tris),
        "rendered_triangles": int(rendered_tris),
        "component_provenance": component_provenance,
        "node_map": node_map,
        "empty_parent_glb_path": str(empty_parent_glb_path) if empty_parent_glb_path else "",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
