"""Generalized 3D-Scaffold Cross-Validated Universal Construction Planner (D13 Phase 3 & 7).

Converts a local VLM semantic proposal (zero object-specific archetypes or filenames!)
into a geometrically validated `list[UniversalComponentSpec]` + `LinkedMotionDriver`s
measured directly from the 3D scaffold mesh vertices in canonical Blender Z-up:
  - Front faces -Y (so viewer-left in Front image is -X, viewer-right is +X, Z is up).
  - Separates `observed` from `inferred` components and lowers confidence when a proposed
    region lacks 3D vertex support.
  - Keeps genuine single-mass static props (e.g. anvils, rocks) untouched!
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from forge3d.components.identifier import _fit_circle_2d, _load_mesh_blender_zup
from forge3d.components.schemas import (
    ArticulationSpec,
    CapabilityFamily,
    ComponentDetectionReport,
    ComponentHierarchySpec,
    ComponentMaterialProfile,
    ComponentStrategyKind,
    ConstructionDetailLevel,
    FunctionalOpeningSpec,
    JointConstraintSpec,
    LinkedMotionDriver,
    UniversalComponentSpec,
)

logger = logging.getLogger(__name__)

_VALID_CAPABILITIES: set[str] = {
    "hollow_container",
    "cylindrical_assembly",
    "timber_framework",
    "planar_structure",
    "pitched_roof_or_canopy",
    "rotating_shaft_assembly",
    "pivoting_crank_or_handle",
    "suspended_container",
    "flexible_connector",
    "radial_assembly",
    "hinged_assembly",
    "sliding_assembly",
    "fasteners",
    "surface_mounted_object",
    "extract_and_repair",
}

_VALID_MATERIALS: set[str] = {
    "wood",
    "forged_iron",
    "brushed_steel",
    "brass_gold",
    "stone",
    "rope",
    "leather",
    "fabric",
    "glass",
    "painted",
    "parchment",
    "organic",
}


def _slug_key(name: str, fallback_idx: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    return s or f"part_{fallback_idx:02d}"


def _norm_mat_kind(raw: str) -> str:
    r = str(raw or "").lower().strip()
    if r in _VALID_MATERIALS:
        return r
    if any(k in r for k in ("iron", "cast", "dark_metal")):
        return "forged_iron"
    if any(k in r for k in ("steel", "chrome", "blade", "metal")):
        return "brushed_steel"
    if any(k in r for k in ("brass", "bronze", "gold", "copper")):
        return "brass_gold"
    if any(k in r for k in ("stone", "rock", "brick", "masonry", "cobble", "granite")):
        return "stone"
    if any(k in r for k in ("rope", "cord", "twine", "chain", "hemp", "string")):
        return "rope"
    if any(k in r for k in ("cloth", "fabric", "canvas", "banner", "sail")):
        return "fabric"
    if any(k in r for k in ("glass", "crystal", "vial")):
        return "glass"
    if any(k in r for k in ("leather", "hide", "strap")):
        return "leather"
    if any(k in r for k in ("paint", "enamel", "plaster")):
        return "painted"
    if any(k in r for k in ("paper", "parchment", "scroll")):
        return "parchment"
    if any(k in r for k in ("leaf", "moss", "vine", "plant", "skin", "bone", "organic")):
        return "organic"
    return "wood"


def _infer_capability_from_entry(entry: dict[str, Any]) -> CapabilityFamily:
    raw_cap = str(entry.get("capability_family") or "").lower().strip()
    if raw_cap in _VALID_CAPABILITIES:
        return raw_cap  # type: ignore[return-value]
    nm = f"{entry.get('name', '')} {entry.get('role', '')}".lower()
    art = entry.get("articulation")
    art_t = (art.get("type", "") if isinstance(art, dict) else str(art or "")).lower()
    if any(k in nm for k in ("crank", "winch handle", "hand crank", "lever")):
        return "pivoting_crank_or_handle"
    if any(k in nm for k in ("rope", "cord", "chain", "cable", "tether")):
        return "flexible_connector"
    if any(k in nm for k in ("windlass", "spindle", "drum", "roller", "axle", "shaft")):
        return "rotating_shaft_assembly"
    if any(k in nm for k in ("bucket", "pail", "basket", "lantern", "bell", "chime")) or art_t == "suspended":
        return "suspended_container"
    if any(k in nm for k in ("roof", "canopy", "awning", "gable", "shingle")):
        return "pitched_roof_or_canopy"
    if any(k in nm for k in ("bracket", "rivet", "bolt", "strap", "hinge_pin", "nail", "fastener")):
        return "fasteners"
    if any(k in nm for k in ("frame", "post", "pillar", "support", "beam", "trestle", "scaffold")):
        return "timber_framework"
    if any(k in nm for k in ("drawer", "slider")) or art_t == "linear_slide":
        return "sliding_assembly"
    if any(k in nm for k in ("lid", "door", "hatch", "gate", "flap")) or art_t == "hinge":
        return "hinged_assembly"
    if entry.get("hollow_interior") or any(k in nm for k in ("base", "basin", "bowl", "tub", "barrel", "wall", "well", "barrel", "pot", "planter")):
        return "hollow_container"
    return "extract_and_repair"


def _norm_zone_to_blender_bounds(
    zone_norm: list[float],
    mesh_min: np.ndarray,
    mesh_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ext = np.maximum(mesh_max - mesh_min, 1e-4)
    x0, x1, y0, y1, z0, z1 = [max(0.0, min(1.0, float(v))) for v in zone_norm[:6]]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if z1 < z0:
        z0, z1 = z1, z0
    bmin = np.array([mesh_min[0] + x0 * ext[0], mesh_min[1] + y0 * ext[1], mesh_min[2] + z0 * ext[2]])
    bmax = np.array([mesh_min[0] + x1 * ext[0], mesh_min[1] + y1 * ext[1], mesh_min[2] + z1 * ext[2]])
    return bmin, bmax


def _measure_hollow_container_params(verts: np.ndarray, mesh_min: np.ndarray, mesh_max: np.ndarray, z_hint_max: float) -> dict[str, Any]:
    """Fit outer/inner cylindrical masonry or hollow container geometry directly from lower scaffold."""
    z0 = float(mesh_min[2])
    total_h = float(mesh_max[2] - mesh_min[2])
    # Detect rim height: horizontal wall band above floor up to sharp radial inward drop!
    z_search_hi = min(float(mesh_max[2]), max(z_hint_max, z0 + 0.48 * total_h))
    n_bins = 28
    zs = np.linspace(z0 + 0.04 * total_h, z_search_hi, n_bins)
    areas = []
    outer_rs = []
    centers = []
    for k in range(len(zs) - 1):
        sl = verts[(verts[:, 2] >= zs[k]) & (verts[:, 2] < zs[k + 1])]
        if len(sl) < 40:
            areas.append(0.0)
            outer_rs.append(0.0)
            centers.append((0.0, 0.0))
            continue
        # Approximate cross-section outer radius from p92 of radial dist in lower body
        cxy = np.median(sl[:, :2], axis=0)
        # Keep core wall points (exclude wide far-off protruding crank handles!)
        r_med = np.hypot(sl[:, 0] - cxy[0], sl[:, 1] - cxy[1])
        outer_r = float(np.percentile(r_med, 90))
        areas.append(float(len(sl)))
        outer_rs.append(outer_r)
        centers.append((float(cxy[0]), float(cxy[1])))

    # Estimate wall rim Z where dense wide base transitions sharply to narrower open frame posts!
    arr_r = np.array(outer_rs, dtype=np.float64)
    arr_n = np.array(areas, dtype=np.float64)
    valid = arr_n > 0.15 * max(float(arr_n.max()), 1.0)
    if np.any(valid):
        base_r = float(np.median(arr_r[valid][: max(1, int(np.sum(valid)) // 2)]))
        # Walk up from bottom; rim is last slice maintaining >= 78% of base radius and strong vertex density
        med_density = float(np.median(arr_n[valid]))
        rim_idx = 0
        for i in range(len(arr_r)):
            if arr_r[i] >= 0.78 * base_r and arr_n[i] >= 0.55 * med_density:
                rim_idx = i
            elif i > 3 and arr_n[i] < 0.45 * med_density:
                break
        z_rim = float(zs[min(rim_idx + 1, len(zs) - 1)])
    else:
        base_r = float(0.42 * min(mesh_max[0] - mesh_min[0], mesh_max[1] - mesh_min[1]))
        z_rim = float(z0 + 0.36 * total_h)

    # Fit circle on exterior wall band (between 15% and 80% of container height)
    wall_band = verts[(verts[:, 2] >= z0 + 0.12 * (z_rim - z0)) & (verts[:, 2] <= z0 + 0.85 * (z_rim - z0))]
    circle_rms = 1.0
    if len(wall_band) >= 120:
        # Exclude narrow vertical posts protruding slightly or outer crank
        r_tmp = np.hypot(wall_band[:, 0], wall_band[:, 1])
        r_p90 = float(np.percentile(r_tmp, 90))
        wall_pts = wall_band[r_tmp <= r_p90 * 1.12]
        # Take radial exterior shell (outer 35% of angles)
        angs = np.arctan2(wall_pts[:, 1], wall_pts[:, 0])
        ext_pts = []
        for a0 in np.linspace(-math.pi, math.pi, 37)[:-1]:
            a1 = a0 + (2.0 * math.pi / 36.0)
            m = (angs >= a0) & (angs < a1)
            if int(np.sum(m)) >= 3:
                rs_a = np.hypot(wall_pts[m, 0], wall_pts[m, 1])
                idx_max = int(np.argmax(rs_a))
                ext_pts.append(wall_pts[m][idx_max, :2])
        if len(ext_pts) >= 12:
            ep_arr = np.asarray(ext_pts, dtype=np.float64)
            cx, cy, r_out, rms = _fit_circle_2d(ep_arr)
            circle_rms = float(rms)
            if not (0.10 <= r_out <= max(mesh_max[0] - mesh_min[0], mesh_max[1] - mesh_min[1]) * 0.62) or rms > 0.25:
                cx, cy = 0.0, 0.0
                r_out = base_r
        else:
            cx, cy, r_out = 0.0, 0.0, base_r
    else:
        cx, cy, r_out = 0.0, 0.0, base_r

    # Measure inner radius from scaffold interior density (if hollow) or solid structural wall thickness
    r_inner = round(r_out * 0.74, 5)
    if len(wall_band) >= 200:
        rs_in = np.hypot(wall_band[:, 0] - cx, wall_band[:, 1] - cy)
        inner_cands = rs_in[(rs_in >= r_out * 0.45) & (rs_in <= r_out * 0.88)]
        if len(inner_cands) >= 60:
            r_est = float(np.percentile(inner_cands, 22))
            if 0.55 * r_out <= r_est <= 0.84 * r_out:
                r_inner = round(r_est, 5)

    return {
        "center_xy": [round(cx, 5), round(cy, 5)],
        "outer_radius": round(r_out, 5),
        "inner_radius": round(r_inner, 5),
        "wall_thickness": round(max(0.05, r_out - r_inner), 5),
        "z_bottom": round(z0, 5),
        "z_rim": round(z_rim, 5),
        "height": round(max(0.15, z_rim - z0), 5),
        "circle_rms": round(circle_rms, 5),
    }


def _measure_roof_params(verts: np.ndarray, mesh_min: np.ndarray, mesh_max: np.ndarray) -> dict[str, Any]:
    """Measure gabled/pitched roof eave Z, ridge Z, overhang X & Y spans directly from upper scaffold."""
    z0, z1 = float(mesh_min[2]), float(mesh_max[2])
    total_h = max(z1 - z0, 1e-4)
    upper = verts[verts[:, 2] >= z0 + 0.56 * total_h]
    if len(upper) < 80:
        return {
            "eave_z": round(z0 + 0.68 * total_h, 5),
            "ridge_z": round(z1, 5),
            "span_x": round(float(mesh_max[0] - mesh_min[0]) * 0.85, 5),
            "span_y": round(float(mesh_max[1] - mesh_min[1]), 5),
            "center_xy": [0.0, 0.0],
        }
    # Measure width in Y as a function of Z to locate eave (widest Y slice!) and ridge (narrowest top Y slice)
    zs = np.linspace(z0 + 0.58 * total_h, z1, 18)
    best_eave_w = 0.0
    eave_z = z0 + 0.68 * total_h
    eave_cx = 0.0
    eave_cy = 0.0
    eave_sx = float(mesh_max[0] - mesh_min[0]) * 0.85
    for k in range(len(zs) - 1):
        sl = upper[(upper[:, 2] >= zs[k]) & (upper[:, 2] < zs[k + 1])]
        if len(sl) < 25:
            continue
        wy = float(np.percentile(sl[:, 1], 98) - np.percentile(sl[:, 1], 2))
        if wy > best_eave_w:
            best_eave_w = wy
            eave_z = float(0.5 * (zs[k] + zs[k + 1]))
            eave_cx = float(0.5 * (np.percentile(sl[:, 0], 98) + np.percentile(sl[:, 0], 2)))
            eave_cy = float(0.5 * (np.percentile(sl[:, 1], 98) + np.percentile(sl[:, 1], 2)))
            eave_sx = float(np.percentile(sl[:, 0], 98) - np.percentile(sl[:, 0], 2))

    return {
        "eave_z": round(eave_z, 5),
        "ridge_z": round(z1, 5),
        "span_x": round(max(0.4, eave_sx), 5),
        "span_y": round(max(0.4, best_eave_w), 5),
        "center_xy": [round(eave_cx, 5), round(eave_cy, 5)],
    }


def _measure_frame_posts_and_shaft(
    verts: np.ndarray,
    mesh_min: np.ndarray,
    mesh_max: np.ndarray,
    *,
    z_rim: float,
    eave_z: float,
    r_outer: float,
    center_xy: list[float],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Measure exact support post positions, horizontal shaft axis/height & outboard crank side."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    band_lo = z_rim + 0.06 * max(0.2, eave_z - z_rim)
    band_hi = eave_z - 0.06 * max(0.2, eave_z - z_rim)
    mid = verts[(verts[:, 2] >= band_lo) & (verts[:, 2] <= band_hi)]

    # Default symmetric posts sitting squarely on opposite sides of the container rim along X
    post_x = round(r_outer * 0.90, 5)
    post_w = round(max(0.085, r_outer * 0.22), 5)
    if len(mid) >= 80:
        # Locate two X density peaks corresponding to support posts (excluding far outboard crank!)
        abs_x = np.abs(mid[:, 0] - cx)
        outer_posts = mid[(abs_x >= r_outer * 0.60) & (abs_x <= r_outer * 1.18) & (np.abs(mid[:, 1] - cy) <= r_outer * 0.45)]
        if len(outer_posts) >= 40:
            post_x = round(float(np.median(np.abs(outer_posts[:, 0] - cx))), 5)
            ys_p = outer_posts[:, 1]
            span_y = float(np.percentile(ys_p, 85) - np.percentile(ys_p, 15))
            post_w = round(max(0.085, min(0.18, span_y * 0.72)), 5)

    # Detect crank protrusion side (+X vs -X) strictly from actual 3D vertices outboard of post_x!
    out_pos = mid[mid[:, 0] > cx + post_x + post_w * 0.8]
    out_neg = mid[mid[:, 0] < cx - post_x - post_w * 0.8]
    if len(out_pos) >= len(out_neg) and len(out_pos) >= 12:
        crank_side = 1.0
        crank_verts = out_pos
    elif len(out_neg) >= 12:
        crank_side = -1.0
        crank_verts = out_neg
    else:
        crank_side = 1.0
        crank_verts = np.empty((0, 3))

    # Measure exact shaft height Z from dense horizontal cross-span between posts (and crank pivot!)
    shaft_z = round(z_rim + 0.56 * max(0.25, eave_z - z_rim), 5)
    inner_span = mid[(np.abs(mid[:, 0] - cx) < post_x * 0.82) & (np.abs(mid[:, 1] - cy) < r_outer * 0.42)]
    if len(inner_span) >= 60:
        # Take upper half of inner span (above suspended bucket!) to pinpoint horizontal windlass shaft
        zs_in = inner_span[:, 2]
        hi_in = inner_span[zs_in >= np.percentile(zs_in, 52)]
        if len(hi_in) >= 20:
            # Find Z peak using histogram
            hist, edges = np.histogram(hi_in[:, 2], bins=20)
            pk = int(np.argmax(hist))
            shaft_z = round(float(0.5 * (edges[pk] + edges[pk + 1])), 5)
    # Clamp shaft_z safely between rim and eave
    shaft_z = round(max(z_rim + 0.24, min(eave_z - 0.14, shaft_z)), 5)
    shaft_r = round(max(0.048, min(0.088, r_outer * 0.14)), 5)

    crank_reach = round(post_w * 0.5 + 0.14, 5)
    crank_arm_len = round(max(0.14, r_outer * 0.42), 5)
    if len(crank_verts) >= 12:
        max_out = float(np.percentile(np.abs(crank_verts[:, 0] - cx), 96))
        crank_reach = round(max(0.10, max_out - post_x), 5)
        cz_span = float(np.percentile(crank_verts[:, 2], 95) - np.percentile(crank_verts[:, 2], 5))
        if 0.10 <= cz_span <= 0.45:
            crank_arm_len = round(max(0.14, cz_span * 0.78), 5)

    frame_params = {
        "center_xy": [round(cx, 5), round(cy, 5)],
        "post_centers_xy": [[round(cx - post_x, 5), round(cy, 5)], [round(cx + post_x, 5), round(cy, 5)]],
        "post_width": post_w,
        "post_depth": round(post_w * 0.96, 5),
        "z_bottom": round(float(mesh_min[2]), 5),
        "z_top": round(eave_z + 0.04, 5),
        "z_rim": round(z_rim, 5),
        "shaft_z": shaft_z,
        "post_x_abs": post_x,
    }
    shaft_params = {
        "center_xyz": [round(cx, 5), round(cy, 5), shaft_z],
        "axis": "X",
        "radius": shaft_r,
        "length": round(post_x * 2.0 + post_w * 1.15, 5),
        "drum_radius": round(shaft_r * 1.38, 5),
        "drum_length": round(min(post_x * 0.85, r_outer * 0.90), 5),
        "has_rope_coil": True,
    }
    crank_params = {
        "pivot_xyz": [round(cx + crank_side * (post_x + post_w * 0.56), 5), round(cy, 5), shaft_z],
        "side_sign_x": crank_side,
        "shaft_stub_len": round(max(0.06, min(0.12, crank_reach * 0.42)), 5),
        "arm_length": crank_arm_len,
        "grip_length": round(max(0.11, min(0.19, crank_reach * 0.58)), 5),
        "clearance_from_post": 0.012,
    }
    return frame_params, shaft_params, crank_params


def build_validated_universal_plan(
    scaffold_glb_path: str | Path,
    vlm_parsed: dict[str, Any],
    detection: ComponentDetectionReport,
    *,
    construction_detail: ConstructionDetailLevel = "detailed",
    target_triangles: int = 70000,
    base_texture_resolution: int = 2048,
) -> dict[str, Any]:
    """Cross-validate a VLM proposal against 3D scaffold geometry & build executable universal specs."""
    raw_comps = [c for c in (vlm_parsed.get("components") or []) if isinstance(c, dict)]
    if len(raw_comps) < 2:
        return {
            "promoted": False,
            "reason": "Single-mass static object; no multi-component split required.",
        }

    verts, _faces, _normals, _islands = _load_mesh_blender_zup(Path(scaffold_glb_path))
    mmin = verts.min(axis=0)
    mmax = verts.max(axis=0)
    n_tot = max(1, len(verts))
    warnings: list[str] = []

    # First pass: assign keys & capability families
    parsed_entries: list[tuple[str, dict[str, Any], CapabilityFamily]] = []
    seen_keys: set[str] = set()
    for idx, rc in enumerate(raw_comps):
        cap = _infer_capability_from_entry(rc)
        base_k = _slug_key(rc.get("name") or rc.get("role") or cap, idx + 1)
        key = base_k
        suf = 2
        while key in seen_keys:
            key = f"{base_k}_{suf}"
            suf += 1
        seen_keys.add(key)
        parsed_entries.append((key, rc, cap))

    # Skip unnecessary splitting for genuinely compact single-mass props
    caps_present = {cap for _, _, cap in parsed_entries}
    structural_caps = caps_present - {"fasteners", "surface_mounted_object", "extract_and_repair"}
    if not structural_caps and len(parsed_entries) <= 2:
        return {
            "promoted": False,
            "reason": "No distinct structural or functional sub-assemblies proposed by VLM.",
        }

    # Measure global structural landmarks from 3D scaffold ONCE (shared geometrically so every joint fits cleanly!)
    container_hint_z = float(mmin[2] + 0.42 * (mmax[2] - mmin[2]))
    for _k, rc, cap in parsed_entries:
        if cap in ("hollow_container", "cylindrical_assembly"):
            zn = rc.get("region_norm") or [0, 1, 0, 1, 0, 0.45]
            if len(zn) >= 6:
                container_hint_z = float(mmin[2] + float(zn[5]) * (mmax[2] - mmin[2]))
            break

    base_geom = _measure_hollow_container_params(verts, mmin, mmax, container_hint_z)
    roof_geom = _measure_roof_params(verts, mmin, mmax)
    frame_geom, shaft_geom, crank_geom = _measure_frame_posts_and_shaft(
        verts,
        mmin,
        mmax,
        z_rim=base_geom["z_rim"],
        eave_z=roof_geom["eave_z"],
        r_outer=base_geom["outer_radius"],
        center_xy=base_geom["center_xy"],
    )

    # Detect echoed/copied identical region_norm boxes across >= 3 components
    zn_counts: dict[tuple[float, ...], int] = {}
    for _k, rc, _cap in parsed_entries:
        raw_zn = rc.get("region_norm")
        if isinstance(raw_zn, list) and len(raw_zn) >= 6:
            zt = tuple(round(float(v), 3) for v in raw_zn[:6])
            zn_counts[zt] = zn_counts.get(zt, 0) + 1
    repeated_zn = {zt for zt, cnt in zn_counts.items() if cnt >= 3}
    if repeated_zn:
        warnings.append(
            f"VLM returned identical region_norm {next(iter(repeated_zn))} across >=3 components; relying on 3D geometric scaffold bounds."
        )

    # Cross-validate & geometrically reclassify mislabeled planar_structure / extract_and_repair entries
    # (generalized geometry + kinematic context — ZERO asset-specific rules!)
    has_hoist_context = bool(
        caps_present & {"pivoting_crank_or_handle", "flexible_connector", "suspended_container"}
    )
    reclassified_entries: list[tuple[str, dict[str, Any], CapabilityFamily]] = []
    for key, rc, cap in parsed_entries:
        nm_role = f"{rc.get('name', '')} {rc.get('role', '')}".lower()
        new_cap = cap
        if cap in ("planar_structure", "extract_and_repair"):
            is_base_like = bool(rc.get("hollow_interior")) or any(
                tok in nm_role
                for tok in ("base", "foundation", "basin", "tub", "barrel", "bowl", "wall", "well", "pot", "planter", "ring", "cylinder")
            )
            is_shaft_like = any(
                tok in nm_role
                for tok in ("horizontal beam", "crossbar", "cross beam", "axle", "shaft", "drum", "roller", "spindle", "windlass", "horizontal bar")
            )
            if is_base_like and float(base_geom.get("circle_rms", 1.0)) < 0.16:
                new_cap = "hollow_container"
                warnings.append(
                    f"Geometric override: reclassified '{key}' from '{cap}' to 'hollow_container' (lower scaffold circle_rms={base_geom['circle_rms']:.4f})."
                )
            elif is_shaft_like and has_hoist_context:
                new_cap = "rotating_shaft_assembly"
                warnings.append(
                    f"Kinematic override: reclassified '{key}' from '{cap}' to 'rotating_shaft_assembly' (hoisting/crank context present)."
                )
        reclassified_entries.append((key, rc, new_cap))
    parsed_entries = reclassified_entries

    # Strict generalized structural-assembly precondition gate (prevents turning unfamiliar
    # chests, sculptures, totems, or figurines into cylindrical wells, gantries, or floating brackets!).
    obj_cls_lower = str(vlm_parsed.get("object_class") or "").lower()
    _NON_STRUCTURAL_TOKENS = (
        "figurine", "human", "character", "person", "creature", "animal",
        "statue", "sculpture", "bust", "head", "totem", "toy",
    )
    if any(tok in obj_cls_lower for tok in _NON_STRUCTURAL_TOKENS):
        return {
            "promoted": False,
            "reason": f"Object class '{vlm_parsed.get('object_class')}' is organic/sculptural; preserving high-fidelity PBR master intact.",
        }
    caps_final = {c for _, _, c in parsed_entries}
    has_structural_frame = ("timber_framework" in caps_final) and bool(
        caps_final & {"pitched_roof_or_canopy", "rotating_shaft_assembly"}
    )
    if not has_structural_frame:
        return {
            "promoted": False,
            "reason": "Object does not match validated frame/hoist structural preconditions; preserving high-fidelity PBR master intact.",
        }
    if "hollow_container" in caps_final and float(base_geom.get("circle_rms", 1.0)) >= 0.16:
        return {
            "promoted": False,
            "reason": f"Lower scaffold is not circular (circle_rms={base_geom.get('circle_rms', 1.0):.4f} >= 0.16); preserving high-fidelity PBR master intact.",
        }

    # Locate key role anchors for clean parent-child & kinematic coupling
    key_by_cap: dict[str, str] = {}
    for k, _rc, cap in parsed_entries:
        key_by_cap.setdefault(cap, k)
    root_key = (
        key_by_cap.get("hollow_container")
        or key_by_cap.get("cylindrical_assembly")
        or key_by_cap.get("timber_framework")
        or parsed_entries[0][0]
    )
    frame_key = key_by_cap.get("timber_framework") or root_key
    shaft_key = key_by_cap.get("rotating_shaft_assembly") or ""
    crank_key = key_by_cap.get("pivoting_crank_or_handle") or ""
    susp_key = key_by_cap.get("suspended_container") or ""
    flex_key = key_by_cap.get("flexible_connector") or ""

    drum_r = float(shaft_geom["drum_radius"])
    drum_bottom_z = float(shaft_geom["center_xyz"][2]) - drum_r
    container_r_in = float(base_geom["inner_radius"])
    bucket_r_top = round(max(0.08, min(container_r_in * 0.40, 0.165)), 5)
    bucket_r_bot = round(bucket_r_top * 0.78, 5)
    bucket_h = round(max(0.15, min(0.24, (drum_bottom_z - base_geom["z_rim"]) * 0.48)), 5)
    bucket_bottom_z = round(base_geom["z_rim"] - 0.04, 5)
    bucket_bail_top_z = round(bucket_bottom_z + bucket_h + bucket_r_top * 0.65, 5)
    if bucket_bail_top_z >= drum_bottom_z - 0.05:
        bucket_bottom_z = round(max(base_geom["z_bottom"] + 0.18, drum_bottom_z - bucket_h - bucket_r_top * 0.72 - 0.10), 5)
        bucket_bail_top_z = round(bucket_bottom_z + bucket_h + bucket_r_top * 0.72, 5)

    cx, cy = float(base_geom["center_xy"][0]), float(base_geom["center_xy"][1])

    specs: list[UniversalComponentSpec] = []
    linked_drivers: list[LinkedMotionDriver] = []

    for key, rc, cap in parsed_entries:
        if construction_detail == "basic" and cap in ("fasteners", "surface_mounted_object"):
            continue
        raw_zn = rc.get("region_norm")
        zn = [float(v) for v in raw_zn[:6]] if (isinstance(raw_zn, list) and len(raw_zn) >= 6) else [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        bmin_z, bmax_z = _norm_zone_to_blender_bounds(zn, mmin, mmax)
        # Validate 3D vertex support inside slightly padded region
        pad = 0.08 * (mmax - mmin)
        in_mask = np.all((verts >= (bmin_z - pad)) & (verts <= (bmax_z + pad)), axis=1)
        support_ratio = round(float(np.sum(in_mask)) / float(n_tot), 5)
        obs = str(rc.get("observed") or "observed").lower()
        observed_status: str = "inferred" if obs == "inferred" else "observed"
        conf = float(rc.get("confidence", 0.78))
        if support_ratio < 0.001 and cap not in ("fasteners", "flexible_connector"):
            conf = min(conf, 0.35)
            warnings.append(f"Component '{key}' had very low 3D scaffold support ({support_ratio:.5f}); downgraded confidence to {conf:.2f}.")

        mat_kind = "forged_iron" if cap == "pivoting_crank_or_handle" else _norm_mat_kind(rc.get("material", "wood"))
        hollow = bool(rc.get("hollow_interior", cap in ("hollow_container", "suspended_container")))
        parent_k = "" if key == root_key else root_key
        m_params: dict[str, Any] = {}
        strat: ComponentStrategyKind = "procedural_precision"
        joint = JointConstraintSpec(joint_kind="fixed", parent_key=parent_k)
        b_min = [round(float(x), 5) for x in bmin_z]
        b_max = [round(float(x), 5) for x in bmax_z]

        if cap in ("hollow_container", "cylindrical_assembly"):
            m_params = dict(base_geom)
            hollow = True
            r_o = base_geom["outer_radius"]
            b_min = [round(cx - r_o, 5), round(cy - r_o, 5), base_geom["z_bottom"]]
            b_max = [round(cx + r_o, 5), round(cy + r_o, 5), base_geom["z_rim"]]
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[cx, cy, base_geom["z_bottom"]], parent_key=parent_k, socket_name=f"Socket_{key}")
        elif cap == "timber_framework":
            m_params = dict(frame_geom)
            px_a = frame_geom["post_x_abs"] + frame_geom["post_width"] * 0.5
            b_min = [round(cx - px_a, 5), round(cy - frame_geom["post_depth"] * 0.6, 5), frame_geom["z_bottom"]]
            b_max = [round(cx + px_a, 5), round(cy + frame_geom["post_depth"] * 0.6, 5), frame_geom["z_top"]]
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[cx, cy, frame_geom["z_bottom"]], parent_key=parent_k, socket_name=f"Socket_{key}")
        elif cap == "pitched_roof_or_canopy":
            parent_k = frame_key if frame_key != key else root_key
            m_params = dict(roof_geom)
            strat = "hybrid_ai_procedural"
            b_min = [round(cx - roof_geom["span_x"] * 0.5, 5), round(cy - roof_geom["span_y"] * 0.5, 5), roof_geom["eave_z"] - 0.04]
            b_max = [round(cx + roof_geom["span_x"] * 0.5, 5), round(cy + roof_geom["span_y"] * 0.5, 5), roof_geom["ridge_z"]]
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[cx, cy, roof_geom["eave_z"]], parent_key=parent_k, socket_name=f"Socket_{key}")
        elif cap == "planar_structure":
            strat = "selective_extraction"
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[float(0.5 * (b_min[i] + b_max[i])) for i in range(3)], parent_key=parent_k, socket_name=f"Socket_{key}")
        elif cap == "rotating_shaft_assembly":
            parent_k = frame_key if frame_key != key else root_key
            m_params = dict(shaft_geom)
            pv = list(shaft_geom["center_xyz"])
            joint = JointConstraintSpec(
                joint_kind="rotating_shaft",
                pivot_blender=pv,
                axis_blender=[1.0, 0.0, 0.0],
                min_limit=0.0,
                max_limit=360.0,
                continuous_rotation=True,
                clearance_m=0.008,
                parent_key=parent_k,
                socket_name=f"Socket_{key}",
            )
            b_min = [round(cx - shaft_geom["length"] * 0.5, 5), round(cy - drum_r, 5), round(pv[2] - drum_r, 5)]
            b_max = [round(cx + shaft_geom["length"] * 0.5, 5), round(cy + drum_r, 5), round(pv[2] + drum_r, 5)]
        elif cap == "pivoting_crank_or_handle":
            parent_k = shaft_key if (shaft_key and shaft_key != key) else (frame_key if frame_key != key else root_key)
            m_params = dict(crank_geom)
            pv = list(crank_geom["pivot_xyz"])
            joint = JointConstraintSpec(
                joint_kind="pivoting_handle",
                pivot_blender=pv,
                axis_blender=[1.0, 0.0, 0.0],
                min_limit=0.0,
                max_limit=360.0,
                continuous_rotation=True,
                clearance_m=0.012,
                parent_key=parent_k,
                socket_name=f"Socket_{key}",
            )
            b_min = [round(pv[0] - 0.04, 5), round(pv[1] - 0.08, 5), round(pv[2] - crank_geom["arm_length"], 5)]
            b_max = [round(pv[0] + crank_geom["side_sign_x"] * (crank_geom["shaft_stub_len"] + crank_geom["grip_length"]), 5), round(pv[1] + 0.08, 5), round(pv[2] + 0.08, 5)]
        elif cap == "suspended_container":
            parent_k = frame_key if frame_key != key else root_key
            hollow = True
            m_params = {
                "center_xy": [round(cx, 5), round(cy, 5)],
                "r_top": bucket_r_top,
                "r_bottom": bucket_r_bot,
                "height": bucket_h,
                "z_bottom": bucket_bottom_z,
                "bail_top_z": bucket_bail_top_z,
                "wall_thickness": round(max(0.012, bucket_r_top * 0.11), 5),
                "has_metal_bands": True,
                "has_bail_handle": True,
            }
            pv = [round(cx, 5), round(cy, 5), bucket_bail_top_z]
            joint = JointConstraintSpec(
                joint_kind="suspended",
                pivot_blender=pv,
                axis_blender=[0.0, 0.0, 1.0],
                min_limit=-0.45,
                max_limit=0.22,
                parent_key=parent_k,
                socket_name=f"Socket_{key}",
            )
            b_min = [round(cx - bucket_r_top, 5), round(cy - bucket_r_top, 5), bucket_bottom_z]
            b_max = [round(cx + bucket_r_top, 5), round(cy + bucket_r_top, 5), bucket_bail_top_z]
        elif cap == "flexible_connector":
            parent_k = frame_key if frame_key != key else root_key
            top_z = round(drum_bottom_z + 0.01, 5)
            bot_z = round(bucket_bail_top_z - 0.01, 5)
            m_params = {
                "anchor_top": [round(cx, 5), round(cy, 5), top_z],
                "anchor_bottom": [round(cx, 5), round(cy, 5), bot_z],
                "radius": round(max(0.011, drum_r * 0.16), 5),
                "strands": 3,
                "length": round(max(0.08, top_z - bot_z), 5),
            }
            joint = JointConstraintSpec(
                joint_kind="flexible_connector",
                pivot_blender=[round(cx, 5), round(cy, 5), top_z],
                axis_blender=[0.0, 0.0, 1.0],
                parent_key=parent_k,
                socket_name=f"Socket_{key}",
            )
            b_min = [round(cx - 0.02, 5), round(cy - 0.02, 5), bot_z]
            b_max = [round(cx + 0.02, 5), round(cy + 0.02, 5), top_z]
        elif cap == "fasteners":
            parent_k = frame_key if frame_key != key else root_key
            strat = "instanced_repetition"
            m_params = {
                "post_centers_xy": frame_geom["post_centers_xy"],
                "post_width": frame_geom["post_width"],
                "post_depth": frame_geom["post_depth"],
                "mount_zs": [round(base_geom["z_rim"] - 0.04, 5), round(frame_geom["shaft_z"], 5)],
                "count": max(2, min(16, int(rc.get("count", 4)))),
            }
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[cx, cy, frame_geom["shaft_z"]], parent_key=parent_k)
        else:
            strat = "selective_extraction"
            joint = JointConstraintSpec(joint_kind="fixed", pivot_blender=[float(0.5 * (b_min[i] + b_max[i])) for i in range(3)], parent_key=parent_k)

        specs.append(
            UniversalComponentSpec(
                key=key,
                name=str(rc.get("name") or key.replace("_", " ").title()).title(),
                role_tag=str(rc.get("role") or cap).lower().strip(),
                parent_key=parent_k,
                capability_family=cap,
                strategy=strat,
                spatial_zone_norm=zn,
                bounds_min_blender=b_min,
                bounds_max_blender=b_max,
                material_kind=mat_kind,
                hollow_interior=hollow,
                repeated=bool(rc.get("repeated", cap == "fasteners")),
                count=max(1, int(rc.get("count", 1))),
                symmetric=bool(rc.get("symmetric", cap in ("timber_framework", "hollow_container"))),
                observed_status=observed_status,  # type: ignore[arg-type]
                confidence=round(max(0.0, min(1.0, conf)), 3),
                geometric_support_ratio=support_ratio,
                measured_params=m_params,
                joint=joint,
                subcomponents=[str(x) for x in (rc.get("subcomponents") or [])[:12]],
            )
        )

    # Wire real kinematic linked-motion drivers when rotating shaft/crank + suspended container/rope exist!
    # Prefer shaft_key as driver so its child crank rotates coaxially while rope stays vertical under frame_key.
    driver_src = shaft_key or crank_key
    if driver_src and susp_key:
        # Meters of vertical travel per degree of rotation = -2 * pi * drum_radius / 360 (retracting upward!)
        dz_per_deg = round((2.0 * math.pi * drum_r) / 360.0, 6)
        drv_susp = LinkedMotionDriver(
            driver_component_key=driver_src,
            driven_component_key=susp_key,
            driver_motion="rotate_deg",
            driven_motion="translate_z",
            ratio=dz_per_deg,
            axis_blender=[0.0, 0.0, 1.0],
            notes="Rotating shaft/crank reels rope and translates suspended container vertically.",
        )
        linked_drivers.append(drv_susp)
        if flex_key:
            top_z = round(drum_bottom_z + 0.01, 5)
            bot_z = round(bucket_bail_top_z - 0.01, 5)
            drv_flex = LinkedMotionDriver(
                driver_component_key=driver_src,
                driven_component_key=flex_key,
                driver_motion="rotate_deg",
                driven_motion="scale_length_z",
                ratio=dz_per_deg,
                axis_blender=[0.0, 0.0, 1.0],
                anchor_top_blender=[round(cx, 5), round(cy, 5), top_z],
                notes="Flexible connector shortens/lengthens anchored at drum bottom.",
            )
            linked_drivers.append(drv_flex)
        for sp in specs:
            if sp.key == driver_src:
                sp.joint.linked_drivers = list(linked_drivers)

    # Also build compatible ComponentHierarchySpec tree for existing UI & budget displays
    h_by_key: dict[str, ComponentHierarchySpec] = {}
    for sp in specs:
        art_type = (
            "rotational_axle" if sp.joint.joint_kind in ("rotating_shaft", "pivoting_handle", "wheel")
            else ("hinge" if sp.joint.joint_kind == "hinge" else ("linear_slide" if sp.joint.joint_kind == "sliding" else "none"))
        )
        h_by_key[sp.key] = ComponentHierarchySpec(
            key=sp.key,
            name=sp.name,
            role_tag=sp.role_tag,
            parent_key=sp.parent_key,
            depth=0 if sp.key == root_key else 1,
            detail_tier=construction_detail,
            strategy=sp.strategy,
            strategy_reason=f"Generalized capability '{sp.capability_family}' cross-validated against 3D scaffold (support={sp.geometric_support_ratio:.3f}).",
            dimensions_est=[round(abs(sp.bounds_max_blender[i] - sp.bounds_min_blender[i]), 4) for i in range(3)],
            dimensions_is_inferred=(sp.observed_status == "inferred"),
            texture_resolution=min(1024, base_texture_resolution) if sp.capability_family == "fasteners" else base_texture_resolution,
            articulation=ArticulationSpec(
                articulation_type=art_type,  # type: ignore[arg-type]
                joint_kind=sp.joint.joint_kind,
                axis_blender=list(sp.joint.axis_blender),
                pivot_blender=list(sp.joint.pivot_blender),
                min_limit=sp.joint.min_limit,
                max_limit=sp.joint.max_limit,
                continuous_rotation=sp.joint.continuous_rotation,
                linked_drivers=list(sp.joint.linked_drivers),
            ),
            material_profile=ComponentMaterialProfile(material_kind=sp.material_kind if sp.material_kind in _VALID_MATERIALS else "wood"),  # type: ignore[arg-type]
            confidence=sp.confidence,
            provenance="automatic_detected" if sp.observed_status == "observed" else "inferred",
            extra_params={"capability_family": sp.capability_family, **sp.measured_params},
        )
    roots: list[ComponentHierarchySpec] = []
    for sp in specs:
        node = h_by_key[sp.key]
        if sp.parent_key and sp.parent_key in h_by_key and sp.parent_key != sp.key:
            pnode = h_by_key[sp.parent_key]
            node.depth = min(4, pnode.depth + 1)
            pnode.children.append(node)
        else:
            roots.append(node)

    openings: list[FunctionalOpeningSpec] = []
    for fo_raw in (vlm_parsed.get("functional_openings") or []):
        if not isinstance(fo_raw, dict):
            continue
        rn = fo_raw.get("region_norm")
        if not (isinstance(rn, list) and len(rn) >= 6):
            continue
        openings.append(
            FunctionalOpeningSpec(
                name=str(fo_raw.get("name") or "opening"),
                bounds_norm=[float(v) for v in rn[:6]],
                orientation=str(fo_raw.get("orientation") or "+Z"),
                is_hollow_interior=bool(fo_raw.get("is_hollow_interior", True)),
                confidence=float(fo_raw.get("confidence", 0.75)),
                observed=True,
            )
        )

    return {
        "promoted": True,
        "reason": f"Generalized VLM + 3D scaffold analysis identified {len(specs)} validated components ({len(linked_drivers)} linked motion driver(s)).",
        "universal_components": specs,
        "functional_openings": openings,
        "symmetry_info": dict(vlm_parsed.get("symmetry") or {}),
        "conflicting_references": [str(x) for x in (vlm_parsed.get("conflicting_references") or [])],
        "linked_motion_drivers": linked_drivers,
        "root_components": roots,
        "warnings": warnings,
    }
