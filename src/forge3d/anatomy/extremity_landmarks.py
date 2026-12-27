"""Universal automatic wrist/ankle boundary detection & parametric digit template builders (R3-C).

Pure NumPy + Trimesh (zero SciPy fallback, zero hardcoded Drake/Scout coordinates).
Automatically detects bilateral hand and foot distal clusters, traces proximally to find
narrowest wrist/ankle constriction planes, computes digit-separation ("mitten") diagnostics,
and builds reusable templates for human 5-finger hands, clawed creature hands, and clawed feet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from forge3d.anatomy.extremity_schemas import (
    DigitSpec,
    ExtremityKind,
    ExtremityReconstructionPlan,
    ExtremitySpec,
    ExtremityStructureType,
)
from forge3d.anatomy.landmarks import _load_verts_blender_zup
from forge3d.core.models import AssetCategory

_NON_EXTREMITY_CATEGORIES = {
    AssetCategory.APPAREL_ARMOR,
    AssetCategory.WEAPON_EQUIPMENT,
    AssetCategory.ARCHITECTURE,
    AssetCategory.FURNITURE_PROP,
    AssetCategory.VEGETATION,
    AssetCategory.VEHICLE_MECHANICAL,
    AssetCategory.ENVIRONMENT,
    AssetCategory.PRECISION,
    AssetCategory.PROP,
}


def select_extremity_strategy(
    asset_category: AssetCategory,
    *,
    species_hint: str = "auto",
) -> tuple[ExtremityStructureType, ExtremityStructureType, str]:
    """Select (hand_strategy, foot_strategy, reason) for an asset category."""
    if asset_category in _NON_EXTREMITY_CATEGORIES:
        return (
            "none_bypass",
            "none_bypass",
            f"Asset category '{asset_category.value}' has no biological extremities; safely bypassed.",
        )
    sh = species_hint.lower().strip()
    if sh in ("human", "humanoid", "character") or (asset_category == AssetCategory.CHARACTER and sh == "auto"):
        return (
            "human_five_finger",
            "none_bypass",
            "Human character routed to 5-finger opposable-thumb hand strategy (boots/feet preserved).",
        )
    if asset_category in (AssetCategory.CREATURE, AssetCategory.ORGANIC) or sh in ("reptilian", "drake", "dragon", "creature"):
        return (
            "clawed_creature_hand",
            "clawed_creature_foot",
            "Creature/organic category routed to 4-digit clawed hands & 3-toe clawed feet.",
        )
    return (
        "none_bypass",
        "none_bypass",
        f"Category '{asset_category.value}' defaults to extremity bypass unless overridden.",
    )


def _norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else fallback.copy()


def _orthonormal_frame(distal: np.ndarray, dorsal_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal (distal, dorsal, lateral) unit vectors."""
    d = _norm(distal, np.array([0.0, 0.0, -1.0]))
    dor = dorsal_hint - d * float(np.dot(dorsal_hint, d))
    if np.linalg.norm(dor) < 1e-4:
        alt = np.array([0.0, -1.0, 0.0]) if abs(d[1]) < 0.8 else np.array([1.0, 0.0, 0.0])
        dor = alt - d * float(np.dot(alt, d))
    dor = _norm(dor, np.array([0.0, -1.0, 0.0]))
    lat = _norm(np.cross(d, dor), np.array([1.0, 0.0, 0.0]))
    dor = _norm(np.cross(lat, d), dor)
    return d, dor, lat


def _estimate_mitten_score(pts_local: np.ndarray, distal_axis: np.ndarray) -> float:
    """Measure [0..1] digit-fusion score across the distal 35% of an extremity cluster.

    Higher score means distal tips form one solid/fused block instead of distinct separated rays.
    """
    if len(pts_local) < 60:
        return 0.5
    s = pts_local @ distal_axis
    s_lo, s_hi = float(np.percentile(s, 62)), float(np.percentile(s, 98))
    band = pts_local[(s >= s_lo) & (s <= s_hi)]
    if len(band) < 25:
        return 0.5
    # Project onto dominant transverse axis perpendicular to distal
    centered = band - band.mean(axis=0)
    proj_perp = centered - np.outer(centered @ distal_axis, distal_axis)
    _, _, vt = np.linalg.svd(proj_perp, full_matrices=False)
    u = proj_perp @ vt[0]
    hist, _ = np.histogram(u, bins=16)
    peak = max(1, int(hist.max()))
    norm_h = hist.astype(np.float64) / float(peak)
    # Interior fill fraction: well-separated digits have deep valleys (< 0.25) between fingers
    occ = float(np.mean(norm_h > 0.28))
    return round(float(np.clip(occ, 0.0, 1.0)), 3)


def make_human_five_finger_digits(side_sign: float) -> list[DigitSpec]:
    """Reusable anatomical 5-finger human hand template (thumb + index/middle/ring/pinky).

    `side_sign = +1.0` anatomical left (+X), `-1.0` anatomical right (-X).
    `base_offset_norm[0]` runs thumb-side (-1) -> pinky-side (+1).
    """
    # Mirror lateral sign consistently so thumb always opposes toward body front (-Y)
    return [
        DigitSpec(
            name="Thumb",
            is_thumb=True,
            base_offset_norm=[-0.88, -0.32, 0.34],
            spread_deg=-42.0 * side_sign,
            pitch_deg=36.0,
            roll_deg=-48.0 * side_sign,
            length_ratio=0.72,
            base_radius_ratio=0.25,
            phalanx_ratios=[0.46, 0.30, 0.24],
            rest_curl_deg=[8.0, 14.0, 10.0],
            has_claw=False,
        ),
        DigitSpec(
            name="Index",
            base_offset_norm=[-0.58, 0.04, 0.96],
            spread_deg=-8.0 * side_sign,
            pitch_deg=4.0,
            length_ratio=0.92,
            base_radius_ratio=0.20,
            phalanx_ratios=[0.44, 0.31, 0.25],
            rest_curl_deg=[10.0, 18.0, 12.0],
            has_claw=False,
        ),
        DigitSpec(
            name="Middle",
            base_offset_norm=[-0.18, 0.07, 1.00],
            spread_deg=-1.0 * side_sign,
            pitch_deg=2.0,
            length_ratio=1.00,
            base_radius_ratio=0.205,
            phalanx_ratios=[0.45, 0.31, 0.24],
            rest_curl_deg=[12.0, 20.0, 14.0],
            has_claw=False,
        ),
        DigitSpec(
            name="Ring",
            base_offset_norm=[0.22, 0.04, 0.96],
            spread_deg=6.0 * side_sign,
            pitch_deg=4.0,
            length_ratio=0.93,
            base_radius_ratio=0.195,
            phalanx_ratios=[0.44, 0.31, 0.25],
            rest_curl_deg=[14.0, 22.0, 14.0],
            has_claw=False,
        ),
        DigitSpec(
            name="Pinky",
            base_offset_norm=[0.62, -0.02, 0.88],
            spread_deg=14.0 * side_sign,
            pitch_deg=6.0,
            length_ratio=0.74,
            base_radius_ratio=0.175,
            phalanx_ratios=[0.43, 0.31, 0.26],
            rest_curl_deg=[16.0, 24.0, 16.0],
            has_claw=False,
        ),
    ]


def make_clawed_creature_hand_digits(side_sign: float) -> list[DigitSpec]:
    """Reusable 4-digit reptilian/creature hand (1 opposable thumb + 3 muscular clawed fingers)."""
    return [
        DigitSpec(
            name="Thumb",
            is_thumb=True,
            base_offset_norm=[-0.86, -0.28, 0.42],
            spread_deg=-40.0 * side_sign,
            pitch_deg=34.0,
            roll_deg=-42.0 * side_sign,
            length_ratio=0.78,
            base_radius_ratio=0.31,
            phalanx_ratios=[0.50, 0.50],
            rest_curl_deg=[12.0, 18.0],
            has_claw=True,
            claw_length_ratio=0.58,
            claw_curve_deg=34.0,
            claw_radius_ratio=0.88,
        ),
        DigitSpec(
            name="Index",
            base_offset_norm=[-0.56, 0.05, 0.96],
            spread_deg=-11.0 * side_sign,
            pitch_deg=6.0,
            length_ratio=0.95,
            base_radius_ratio=0.28,
            phalanx_ratios=[0.44, 0.32, 0.24],
            rest_curl_deg=[16.0, 22.0, 18.0],
            has_claw=True,
            claw_length_ratio=0.62,
            claw_curve_deg=36.0,
            claw_radius_ratio=0.86,
        ),
        DigitSpec(
            name="Middle",
            base_offset_norm=[0.0, 0.08, 1.00],
            spread_deg=0.0,
            pitch_deg=4.0,
            length_ratio=1.04,
            base_radius_ratio=0.29,
            phalanx_ratios=[0.44, 0.32, 0.24],
            rest_curl_deg=[18.0, 24.0, 18.0],
            has_claw=True,
            claw_length_ratio=0.68,
            claw_curve_deg=38.0,
            claw_radius_ratio=0.88,
        ),
        DigitSpec(
            name="Outer",
            base_offset_norm=[0.56, 0.02, 0.92],
            spread_deg=14.0 * side_sign,
            pitch_deg=8.0,
            length_ratio=0.88,
            base_radius_ratio=0.27,
            phalanx_ratios=[0.44, 0.32, 0.24],
            rest_curl_deg=[20.0, 26.0, 20.0],
            has_claw=True,
            claw_length_ratio=0.58,
            claw_curve_deg=36.0,
            claw_radius_ratio=0.84,
        ),
    ]


def make_clawed_creature_foot_digits(side_sign: float) -> list[DigitSpec]:
    """Reusable 3-toe splayed clawed creature foot template resting flush on ground."""
    return [
        DigitSpec(
            name="Toe_Inner",
            base_offset_norm=[-0.62, 0.0, 0.94],
            spread_deg=-19.0 * side_sign,
            pitch_deg=-3.0,
            length_ratio=0.88,
            base_radius_ratio=0.33,
            phalanx_ratios=[0.52, 0.48],
            rest_curl_deg=[2.0, 6.0],
            has_claw=True,
            claw_length_ratio=0.64,
            claw_curve_deg=24.0,
            claw_radius_ratio=0.90,
        ),
        DigitSpec(
            name="Toe_Middle",
            base_offset_norm=[0.0, 0.04, 1.00],
            spread_deg=0.0,
            pitch_deg=-2.0,
            length_ratio=1.02,
            base_radius_ratio=0.35,
            phalanx_ratios=[0.52, 0.48],
            rest_curl_deg=[2.0, 6.0],
            has_claw=True,
            claw_length_ratio=0.72,
            claw_curve_deg=25.0,
            claw_radius_ratio=0.92,
        ),
        DigitSpec(
            name="Toe_Outer",
            base_offset_norm=[0.62, 0.0, 0.92],
            spread_deg=20.0 * side_sign,
            pitch_deg=-3.0,
            length_ratio=0.84,
            base_radius_ratio=0.32,
            phalanx_ratios=[0.52, 0.48],
            rest_curl_deg=[2.0, 6.0],
            has_claw=True,
            claw_length_ratio=0.62,
            claw_curve_deg=24.0,
            claw_radius_ratio=0.88,
        ),
    ]


def _detect_hand_frame_for_side(
    vb: np.ndarray,
    side_sign: float,
    structure_type: ExtremityStructureType,
    skin_rgb: list[int],
    palm_rgb: list[int],
    claw_rgb: list[int],
) -> ExtremitySpec | None:
    """Detect wrist constriction plane and distal hand frame on one lateral side (+X left / -X right)."""
    bmin = vb.min(axis=0)
    bmax = vb.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-4)
    height = float(ext[2])
    width = float(ext[0])
    z0 = float(bmin[2])

    # Estimate torso midline X and half-width in chest band (avoids grabbing torso ribs)
    cx = float(np.median(vb[:, 0]))
    dx_signed = (vb[:, 0] - cx) * side_sign
    # Arm/hand candidates: laterally outside central 52% of max half-span, mid-body height
    arm_band = (
        (dx_signed > 0.25 * width)
        & (vb[:, 2] >= z0 + 0.16 * height)
        & (vb[:, 2] <= z0 + 0.62 * height)
    )
    av = vb[arm_band]
    if len(av) < 80:
        return None

    # Find distal hand tip region: lowest Z among the most-lateral 45% of arm points
    lat_thr = float(np.percentile((av[:, 0] - cx) * side_sign, 52))
    outer_av = av[((av[:, 0] - cx) * side_sign) >= lat_thr]
    if len(outer_av) < 40:
        outer_av = av
    tip_z_cut = float(np.percentile(outer_av[:, 2], 14))
    tip_pts = outer_av[outer_av[:, 2] <= tip_z_cut]
    tip_ctr = np.median(tip_pts, axis=0)

    # Trace up tightly along Z to find true wrist/cuff constriction (never climb onto forearm/bracer)
    z_scan = np.linspace(tip_ctr[2] + 0.055 * height, tip_ctr[2] + 0.115 * height, 10)
    best_z = float(tip_ctr[2] + 0.085 * height)
    best_area = float("inf")
    best_slice: np.ndarray | None = None
    for zc in z_scan:
        sm = np.abs(av[:, 2] - zc) < 0.012 * height
        sv = av[sm]
        if len(sv) < 12:
            continue
        # Cluster around X of tip_ctr so we don't catch stray thigh/chest verts
        near_x = np.abs(sv[:, 0] - tip_ctr[0]) < 0.14 * width
        sv = sv[near_x]
        if len(sv) < 10:
            continue
        rx = 0.5 * (float(np.percentile(sv[:, 0], 95)) - float(np.percentile(sv[:, 0], 5)))
        ry = 0.5 * (float(np.percentile(sv[:, 1], 95)) - float(np.percentile(sv[:, 1], 5)))
        area = rx * ry
        if area > 1e-6 and area < best_area:
            best_area = area
            best_z = float(zc)
            best_slice = sv

    if best_slice is None or len(best_slice) < 10:
        return None

    wrist_ctr = np.array([
        float(np.median(best_slice[:, 0])),
        float(np.median(best_slice[:, 1])),
        best_z,
    ])
    wrist_rx = max(0.018, 0.5 * (float(np.percentile(best_slice[:, 0], 95)) - float(np.percentile(best_slice[:, 0], 5))))
    wrist_ry = max(0.018, 0.5 * (float(np.percentile(best_slice[:, 1], 95)) - float(np.percentile(best_slice[:, 1], 5))))

    # Hand distal cluster strictly below wrist plane near wrist X
    hand_m = (
        (vb[:, 2] <= best_z)
        & (vb[:, 2] >= tip_ctr[2] - 0.02 * height)
        & (np.abs(vb[:, 0] - wrist_ctr[0]) < max(0.14 * width, wrist_rx * 3.2))
        & (np.abs(vb[:, 1] - wrist_ctr[1]) < max(0.14 * width, wrist_ry * 3.2))
    )
    hv = vb[hand_m]
    if len(hv) < 40:
        return None

    hand_len = max(0.045, float(best_z - hv[:, 2].min()))
    distal_raw = _norm(tip_ctr - wrist_ctr, np.array([0.0, 0.0, -1.0]))
    # Keep distal axis pointing generally downward with natural slight forward/outward angle
    if distal_raw[2] > -0.35:
        distal_raw = _norm(np.array([distal_raw[0] * 0.5, distal_raw[1] * 0.5, -0.9]), np.array([0.0, 0.0, -1.0]))
    # Dorsal faces outward (+X/-X away from torso) and slightly forward-upward
    dorsal_hint = np.array([side_sign * 0.92, -0.32, 0.15])
    distal, dorsal, lateral = _orthonormal_frame(distal_raw, dorsal_hint)
    # Orient lateral axis so thumb (-1) sits toward front (-Y) and pinky (+1) toward back (+Y)
    if float(np.dot(lateral, np.array([0.0, 1.0, 0.0]))) < 0.0:
        lateral = -lateral

    mitten = _estimate_mitten_score(hv - wrist_ctr, distal)
    if structure_type == "human_five_finger":
        palm_len = hand_len * 0.46
        palm_w = max(wrist_rx, wrist_ry) * 1.48
        palm_t = palm_w * 0.34
        digit_len = hand_len * 0.56
        digits = make_human_five_finger_digits(side_sign)
    else:
        palm_len = hand_len * 0.46
        palm_w = max(wrist_rx, wrist_ry) * 1.62
        palm_t = palm_w * 0.50
        digit_len = hand_len * 0.54
        digits = make_clawed_creature_hand_digits(side_sign)

    kind: ExtremityKind = "hand_left" if side_sign > 0 else "hand_right"
    return ExtremitySpec(
        kind=kind,
        structure_type=structure_type,
        side_sign=side_sign,
        boundary_center_bl=[round(float(x), 5) for x in wrist_ctr],
        boundary_normal_bl=[round(float(x), 5) for x in distal],
        dorsal_axis_bl=[round(float(x), 5) for x in dorsal],
        lateral_axis_bl=[round(float(x), 5) for x in lateral],
        wrist_radius_major=round(float(max(wrist_rx, wrist_ry)), 5),
        wrist_radius_minor=round(float(min(wrist_rx, wrist_ry)), 5),
        palm_length=round(float(palm_len), 5),
        palm_width=round(float(palm_w), 5),
        palm_thickness=round(float(palm_t), 5),
        digit_base_length=round(float(digit_len), 5),
        digits=digits,
        skin_rgb=skin_rgb,
        palm_pad_rgb=palm_rgb,
        claw_rgb=claw_rgb,
        mitten_diagnostic_score=mitten,
        source="auto_detected",
        notes=f"Auto-detected wrist constriction (mitten_fusion={mitten:.2f}).",
    )


def _detect_foot_frame_for_side(
    vb: np.ndarray,
    side_sign: float,
    structure_type: ExtremityStructureType,
    skin_rgb: list[int],
    palm_rgb: list[int],
    claw_rgb: list[int],
) -> ExtremitySpec | None:
    """Detect ankle constriction plane and grounded foot frame on one side."""
    bmin = vb.min(axis=0)
    bmax = vb.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-4)
    height = float(ext[2])
    width = float(ext[0])
    z0 = float(bmin[2])
    cx = float(np.median(vb[:, 0]))

    # Ground contact band excluding central tail (tail sits near X=cx, Y>0)
    foot_band = (
        (((vb[:, 0] - cx) * side_sign) > 0.04 * width)
        & (vb[:, 2] <= z0 + 0.14 * height)
        & (vb[:, 1] <= float(np.percentile(vb[:, 1], 75)))
    )
    fv = vb[foot_band]
    if len(fv) < 80:
        return None

    # Find ankle constriction just above the splayed toes/instep
    z_scan = np.linspace(z0 + 0.055 * height, z0 + 0.135 * height, 8)
    best_z = z0 + 0.085 * height
    best_area = float("inf")
    best_slice: np.ndarray | None = None
    for zc in z_scan:
        sv = fv[np.abs(fv[:, 2] - zc) < 0.010 * height]
        if len(sv) < 12:
            continue
        rx = 0.5 * (float(np.percentile(sv[:, 0], 95)) - float(np.percentile(sv[:, 0], 5)))
        ry = 0.5 * (float(np.percentile(sv[:, 1], 95)) - float(np.percentile(sv[:, 1], 5)))
        area = rx * ry
        if area > 1e-6 and area < best_area:
            best_area = area
            best_z = float(zc)
            best_slice = sv

    if best_slice is None or len(best_slice) < 10:
        return None

    ankle_ctr = np.array([
        float(np.median(best_slice[:, 0])),
        float(np.median(best_slice[:, 1])),
        best_z,
    ])
    ankle_rx = max(0.025, 0.5 * (float(np.percentile(best_slice[:, 0], 95)) - float(np.percentile(best_slice[:, 0], 5))))
    ankle_ry = max(0.025, 0.5 * (float(np.percentile(best_slice[:, 1], 95)) - float(np.percentile(best_slice[:, 1], 5))))

    foot_pts = fv[fv[:, 2] <= best_z]
    if len(foot_pts) < 40:
        return None
    fwd_len = max(0.08, float(ankle_ctr[1] - foot_pts[:, 1].min()))
    foot_w = max(ankle_rx * 2.1, float(np.percentile(foot_pts[:, 0], 96) - np.percentile(foot_pts[:, 0], 4)) * 0.65)
    ground_z = float(foot_pts[:, 2].min())

    # Foot forward axis is canonical -Y with slight outward splay
    distal_raw = _norm(np.array([side_sign * 0.14, -1.0, 0.0]), np.array([0.0, -1.0, 0.0]))
    dorsal_hint = np.array([0.0, 0.0, 1.0])
    distal, dorsal, lateral = _orthonormal_frame(distal_raw, dorsal_hint)
    if float(np.dot(lateral, np.array([side_sign, 0.0, 0.0]))) < 0.0:
        lateral = -lateral

    mitten = _estimate_mitten_score(foot_pts - ankle_ctr, distal)
    kind: ExtremityKind = "foot_left" if side_sign > 0 else "foot_right"
    return ExtremitySpec(
        kind=kind,
        structure_type=structure_type,
        side_sign=side_sign,
        boundary_center_bl=[round(float(x), 5) for x in ankle_ctr],
        boundary_normal_bl=[round(float(x), 5) for x in distal],
        dorsal_axis_bl=[round(float(x), 5) for x in dorsal],
        lateral_axis_bl=[round(float(x), 5) for x in lateral],
        wrist_radius_major=round(float(max(ankle_rx, ankle_ry)), 5),
        wrist_radius_minor=round(float(min(ankle_rx, ankle_ry)), 5),
        palm_length=round(float(fwd_len * 0.56), 5),
        palm_width=round(float(foot_w), 5),
        palm_thickness=round(float(max(0.035, (best_z - ground_z) * 0.70)), 5),
        digit_base_length=round(float(fwd_len * 0.44), 5),
        ground_z_bl=round(ground_z, 5),
        digits=make_clawed_creature_foot_digits(side_sign),
        skin_rgb=skin_rgb,
        palm_pad_rgb=palm_rgb,
        claw_rgb=claw_rgb,
        mitten_diagnostic_score=mitten,
        source="auto_detected",
        notes=f"Auto-detected ankle constriction (mitten_fusion={mitten:.2f}).",
    )


def build_extremity_plan(
    mesh_path: str | Path,
    asset_category: AssetCategory,
    *,
    asset_name: str = "Asset",
    species_hint: str = "auto",
    sides: tuple[str, ...] = ("hand_left", "hand_right", "foot_left", "foot_right"),
    skin_rgb: list[int] | None = None,
    palm_pad_rgb: list[int] | None = None,
    claw_rgb: list[int] | None = None,
    functional_refs: list[Any] | None = None,
) -> ExtremityReconstructionPlan:
    """Detect extremities automatically and construct a reusable ExtremityReconstructionPlan."""
    hand_st, foot_st, reason = select_extremity_strategy(asset_category, species_hint=species_hint)
    if hand_st == "none_bypass" and foot_st == "none_bypass":
        return ExtremityReconstructionPlan(
            asset_name=asset_name,
            asset_category=asset_category,
            strategy_kind="none_bypass",
            bypass_reason=reason,
            provenance_audit={"strategy": "auto_detected (non-biological bypass)"},
        )

    vb, _ = _load_verts_blender_zup(mesh_path)
    def_skin = skin_rgb or ([198, 156, 128] if hand_st == "human_five_finger" else [64, 82, 98])
    def_palm = palm_pad_rgb or ([186, 140, 118] if hand_st == "human_five_finger" else [118, 106, 92])
    def_claw = claw_rgb or [218, 204, 172]

    ext_list: list[ExtremitySpec] = []
    if hand_st != "none_bypass":
        detected_hands: list[ExtremitySpec] = []
        for kind, sign in (("hand_left", 1.0), ("hand_right", -1.0)):
            if kind in sides:
                sp = _detect_hand_frame_for_side(vb, sign, hand_st, def_skin, def_palm, def_claw)
                if sp is not None:
                    detected_hands.append(sp)
        # Symmetric outlier guard: if one wrist climbed higher than the other by > 4% height, match lower Z
        if len(detected_hands) == 2:
            h_span = float(vb[:, 2].max() - vb[:, 2].min())
            hl, hr = detected_hands[0], detected_hands[1]
            if abs(hl.boundary_center_bl[2] - hr.boundary_center_bl[2]) > 0.04 * h_span:
                low = hl if hl.boundary_center_bl[2] < hr.boundary_center_bl[2] else hr
                high = hr if low is hl else hl
                high.boundary_center_bl[2] = low.boundary_center_bl[2]
                high.palm_length = low.palm_length
                high.palm_width = low.palm_width
                high.palm_thickness = low.palm_thickness
                high.digit_base_length = low.digit_base_length
                high.wrist_radius_major = low.wrist_radius_major
                high.wrist_radius_minor = low.wrist_radius_minor
        ext_list.extend(detected_hands)
    if foot_st != "none_bypass":
        for kind, sign in (("foot_left", 1.0), ("foot_right", -1.0)):
            if kind in sides:
                sp = _detect_foot_frame_for_side(vb, sign, foot_st, def_skin, def_palm, def_claw)
                if sp is not None:
                    ext_list.append(sp)

    has_hand_ref = False
    has_foot_ref = False
    if functional_refs:
        from forge3d.references.functional_refs import find_functional_references

        has_hand_ref = bool(find_functional_references(functional_refs, state_tags={"hand_palm", "hand_back"}))
        has_foot_ref = bool(find_functional_references(functional_refs, state_tags={"foot_detail"}))

    return ExtremityReconstructionPlan(
        asset_name=asset_name,
        asset_category=asset_category,
        strategy_kind=hand_st if hand_st != "none_bypass" else foot_st,
        bypass_reason="" if ext_list else "No bilateral extremity clusters detected within bounds.",
        extremities=ext_list,
        provenance_audit={
            "strategy": f"auto_detected ({reason})",
            "hand_boundaries": "auto_detected",
            "foot_boundaries": "auto_detected" if foot_st != "none_bypass" else "bypassed",
            "digit_templates": (
                "user_supplied_guided" if (has_hand_ref or has_foot_ref)
                else "inferred_parametric_template"
            ),
        },
    )
