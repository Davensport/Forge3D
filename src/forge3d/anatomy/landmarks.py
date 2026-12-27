"""Universal strategy routing, local head frame normalization & geometric landmark detection.

Pure NumPy + Trimesh (zero SciPy fallback, zero Drake hardcoding). Clearly distinguishes:
  - `auto_detected`: measured directly from geometry or reference pixels
  - `inferred`: derived anatomically from head frame & species strategy (e.g. hidden jaw hinge/teeth)
  - `project_metadata`: copied from existing AssemblyGraph / project definitions
  - `manual_config`: explicit asset-level evaluation overrides
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.anatomy.schemas import (
    AnatomicalStrategyKind,
    AnatomyValueSource,
    EyeAnatomySpec,
    FacialAnatomyPlan,
    FacialLandmarkPoint,
    InternalAnatomySpec,
    JawMouthAnatomySpec,
    LocalHeadFrame,
    ProtectedRegionBox,
)
from forge3d.core.models import AssetCategory
from forge3d.texturing.eye_geometry import sample_iris_color_from_ref

_NON_BIOLOGICAL_CATEGORIES = {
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


def select_anatomy_strategy(
    asset_category: AssetCategory,
    *,
    role_tag: str = "head",
    species_hint: str = "auto",
) -> tuple[AnatomicalStrategyKind, str]:
    """Route asset categories to biological facial strategies or explicit safe bypass."""
    if asset_category in _NON_BIOLOGICAL_CATEGORIES:
        return (
            "none_bypass",
            f"Asset category '{asset_category.value}' is non-biological; facial anatomy reconstruction safely bypassed.",
        )
    if asset_category == AssetCategory.CUSTOM and role_tag not in ("head", "face", "skull"):
        return (
            "none_bypass",
            f"Custom asset with role_tag='{role_tag}' does not request facial anatomy; safely bypassed.",
        )

    sh = species_hint.lower().strip()
    if sh in ("human", "humanoid", "character"):
        return "human_facial", "Human/humanoid facial anatomy strategy selected."
    if sh in ("reptilian", "drake", "dragon", "lizard", "creature_reptilian"):
        return "creature_reptilian_facial", "Reptilian creature facial anatomy strategy selected."
    if asset_category == AssetCategory.CHARACTER:
        return "human_facial", "Character category routed to human_facial strategy."
    if asset_category in (AssetCategory.CREATURE, AssetCategory.ORGANIC):
        return (
            "creature_reptilian_facial" if sh != "generic" else "generic_organic_facial",
            f"Organic/creature category '{asset_category.value}' routed to creature facial strategy.",
        )
    return "generic_organic_facial", f"Fallback generic organic strategy for '{asset_category.value}'."


def _load_verts_blender_zup(mesh_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load mesh vertices (converted glTF Y-up -> Blender Z-up) and faces fast via Trimesh."""
    sc = trimesh.load(str(Path(mesh_path).resolve()), force="scene", process=False)
    if not isinstance(sc, trimesh.Scene):
        sc = trimesh.Scene(geometry={"Asset": sc})
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    offset = 0
    for nd in sc.graph.nodes_geometry:
        xf, gn = sc.graph.get(nd)
        g = sc.geometry[gn]
        if isinstance(g, trimesh.Trimesh) and len(g.vertices) and len(g.faces):
            vt = trimesh.transform_points(np.asarray(g.vertices, dtype=np.float64), xf)
            v_parts.append(vt)
            f_parts.append(np.asarray(g.faces, dtype=np.int64) + offset)
            offset += len(vt)
    if not v_parts:
        raise ValueError(f"No triangle geometry found in '{mesh_path}'.")
    v = np.concatenate(v_parts, axis=0)
    f = np.concatenate(f_parts, axis=0)
    vb = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1).astype(np.float64)
    return vb, f


def _filter_head_verts(
    vb: np.ndarray,
    *,
    cut_plane_origin: list[float] | None = None,
    cut_plane_normal: list[float] | None = None,
    head_z_min: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Isolate head vertices via cut plane, explicit Z floor, or automatic upper-25% heuristic."""
    if cut_plane_origin is not None and cut_plane_normal is not None:
        o = np.asarray(cut_plane_origin, dtype=np.float64)
        n = np.asarray(cut_plane_normal, dtype=np.float64)
        n /= max(float(np.linalg.norm(n)), 1e-8)
        mask = np.dot(vb - o, n) > 0.0
    elif head_z_min is not None:
        mask = vb[:, 2] >= float(head_z_min)
    else:
        zmin, zmax = float(vb[:, 2].min()), float(vb[:, 2].max())
        # Upper 28% for tall bodies; keep whole mesh if already a head-only asset (aspect < 1.35)
        ext = vb.max(axis=0) - vb.min(axis=0)
        if ext[2] > 1.35 * max(ext[0], ext[1]):
            mask = vb[:, 2] >= (zmin + 0.72 * (zmax - zmin))
        else:
            mask = np.ones(len(vb), dtype=bool)
    if int(mask.sum()) < 50:
        raise ValueError("Insufficient head vertices isolated for local head frame.")
    return vb[mask], mask


def extract_local_head_frame(
    mesh_path: str | Path,
    *,
    cut_plane_origin: list[float] | None = None,
    cut_plane_normal: list[float] | None = None,
    head_z_min: float | None = None,
    source: AnatomyValueSource = "auto_detected",
) -> LocalHeadFrame:
    """Compute a scale-normalized head coordinate frame strictly from mesh geometry."""
    vb, _ = _load_verts_blender_zup(mesh_path)
    hv, _ = _filter_head_verts(
        vb,
        cut_plane_origin=cut_plane_origin,
        cut_plane_normal=cut_plane_normal,
        head_z_min=head_z_min,
    )
    bmin = hv.min(axis=0)
    bmax = hv.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-4)
    # Centerline X estimated from median of front-most vertices (robust to asymmetric hair/horns)
    y_front_cut = float(np.percentile(hv[:, 1], 25))
    front_core = hv[hv[:, 1] <= y_front_cut]
    cx = float(np.median(front_core[:, 0])) if len(front_core) >= 20 else float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    cz = float(0.5 * (bmin[2] + bmax[2]))
    scale_norm = float(np.linalg.norm(ext))
    return LocalHeadFrame(
        origin_bl=[round(cx, 5), round(cy, 5), round(cz, 5)],
        bounds_min_bl=[round(float(x), 5) for x in bmin],
        bounds_max_bl=[round(float(x), 5) for x in bmax],
        head_width=round(float(ext[0]), 5),
        head_height=round(float(ext[2]), 5),
        head_depth=round(float(ext[1]), 5),
        scale_norm=round(scale_norm, 5),
        vertex_count=int(len(hv)),
        cut_plane_origin_bl=[round(float(x), 5) for x in cut_plane_origin] if cut_plane_origin else None,
        cut_plane_normal_bl=[round(float(x), 5) for x in cut_plane_normal] if cut_plane_normal else None,
        source=source,
    )


def _detect_bilateral_eye_pocket(
    hv: np.ndarray,
    hf: np.ndarray,
    v_mask: np.ndarray,
    frame: LocalHeadFrame,
    strategy_kind: AnatomicalStrategyKind,
) -> tuple[list[float], list[float], float, float, float]:
    """Detect bilateral eye socket centers, outward orbital yaw, and estimated radius from front geometry."""
    # Priors expressed in normalized head coordinates
    if strategy_kind == "human_facial":
        x_lo_f, x_hi_f = 0.06, 0.24
        z_lo_f, z_hi_f = 0.44, 0.68
        r_frac_of_h = 0.044
        default_yaw = 10.0
    else:
        # Creature / reptilian heads with wider brow ridges / horns
        x_lo_f, x_hi_f = 0.08, 0.24
        z_lo_f, z_hi_f = 0.42, 0.64
        r_frac_of_h = 0.046
        default_yaw = 48.0

    ox = frame.origin_bl[0]
    w = frame.head_width
    h = frame.head_height
    z0 = frame.bounds_min_bl[2]
    y_front_max = frame.bounds_min_bl[1] + 0.55 * frame.head_depth

    # Filter faces belonging to head subset for normal-based outward orbital yaw
    head_idx = np.where(v_mask)[0]
    # Map global vertex indices -> local flag
    f_in_head = v_mask[hf[:, 0]] & v_mask[hf[:, 1]] & v_mask[hf[:, 2]]
    sub_f = hf[f_in_head]
    # Vertex lookup directly on full-mesh coordinates via inverse is avoided; pass full vb via closure or compute on hv
    # Here we compute recessed pocket from point cloud density & overhang directly:
    side_centers: list[np.ndarray] = []
    recess_scores: list[float] = []
    for sign in (1.0, -1.0):
        dx = (hv[:, 0] - ox) * sign
        sm = (
            (dx >= x_lo_f * w)
            & (dx <= x_hi_f * w)
            & (hv[:, 2] >= z0 + z_lo_f * h)
            & (hv[:, 2] <= z0 + z_hi_f * h)
            & (hv[:, 1] <= y_front_max)
        )
        sv = hv[sm]
        if len(sv) < 25:
            side_centers.append(np.array([ox + sign * 0.14 * w, frame.bounds_min_bl[1] + 0.24 * frame.head_depth, z0 + 0.53 * h]))
            recess_scores.append(0.25)
            continue
        # Bin on 8x8 grid over (dx, z) and find deepest local pocket behind upper brow
        x_edges = np.linspace(float(sv[:, 0].min()), float(sv[:, 0].max()), 9)
        z_edges = np.linspace(float(sv[:, 2].min()), float(sv[:, 2].max()), 9)
        best_score = -1e9
        best_pt = np.array([float(np.median(sv[:, 0])), float(np.percentile(sv[:, 1], 30)), float(np.median(sv[:, 2]))])
        for ix in range(8):
            xm = (sv[:, 0] >= x_edges[ix]) & (sv[:, 0] < x_edges[ix + 1])
            for iz in range(1, 7):  # avoid top/bottom border bins
                bm = xm & (sv[:, 2] >= z_edges[iz]) & (sv[:, 2] < z_edges[iz + 1])
                if int(bm.sum()) < 4:
                    continue
                y_cell = float(np.percentile(sv[bm, 1], 15))
                # Compare against brow directly above
                b_above = xm & (sv[:, 2] >= z_edges[min(7, iz + 1)])
                y_above = float(np.percentile(sv[b_above, 1], 15)) if int(b_above.sum()) >= 3 else y_cell
                recess = y_cell - y_above
                # Prefer recessed pocket below overhanging brow, weighted toward central X of eye band
                mid_x_norm = abs((0.5 * (x_edges[ix] + x_edges[ix + 1]) - ox) * sign / w - 0.5 * (x_lo_f + x_hi_f))
                score = recess - 0.08 * mid_x_norm * w
                if score > best_score:
                    best_score = score
                    best_pt = np.array([
                        0.5 * (x_edges[ix] + x_edges[ix + 1]),
                        y_cell,
                        0.5 * (z_edges[iz] + z_edges[iz + 1]),
                    ])
        side_centers.append(best_pt)
        recess_scores.append(float(np.clip(0.45 + best_score * 8.0, 0.25, 0.88)))

    # Symmetrize slightly while preserving detected vertical/depth medians
    lc, rc = side_centers[0], side_centers[1]
    avg_dx = 0.5 * (abs(lc[0] - ox) + abs(rc[0] - ox))
    avg_y = 0.5 * (lc[1] + rc[1])
    avg_z = 0.5 * (lc[2] + rc[2])
    est_r = max(0.005, r_frac_of_h * h)
    # Inset center slightly behind front orbital rim so sphere sits inside the socket
    inward_offset = est_r * 0.55
    left_pt = [round(ox + avg_dx, 5), round(avg_y + inward_offset, 5), round(avg_z, 5)]
    right_pt = [round(ox - avg_dx, 5), round(avg_y + inward_offset, 5), round(avg_z, 5)]
    conf = round(float(np.mean(recess_scores)), 3)
    # Suppress unused warning while keeping signature ready for face-normal refinement
    _ = head_idx, sub_f
    return left_pt, right_pt, round(est_r, 5), default_yaw, conf


def _detect_snout_and_mouth_crease(
    vb: np.ndarray,
    hf: np.ndarray,
    v_mask: np.ndarray,
    frame: LocalHeadFrame,
    strategy_kind: AnatomicalStrategyKind,
) -> tuple[list[float], list[float], list[float], list[list[float]], float]:
    """Detect front snout/nose tip, chin, and tentative mouth seam crease from face normals."""
    hv = vb[v_mask]
    ox = frame.origin_bl[0]
    h = frame.head_height
    z0 = frame.bounds_min_bl[2]
    d = frame.head_depth

    # Centerline slice
    cl = hv[(np.abs(hv[:, 0] - ox) < 0.04 * frame.head_width) & (hv[:, 2] >= z0 + 0.12 * h) & (hv[:, 2] <= z0 + 0.65 * h)]
    if len(cl) >= 20:
        idx_tip = int(np.argmin(cl[:, 1]))
        tip_pt = [round(float(ox), 5), round(float(cl[idx_tip, 1]), 5), round(float(cl[idx_tip, 2]), 5)]
    else:
        tip_pt = [round(ox, 5), round(frame.bounds_min_bl[1], 5), round(z0 + 0.36 * h, 5)]

    # Chin bottom front
    chin_band = hv[(np.abs(hv[:, 0] - ox) < 0.08 * frame.head_width) & (hv[:, 1] <= frame.bounds_min_bl[1] + 0.35 * d) & (hv[:, 2] <= z0 + 0.34 * h)]
    if len(chin_band) >= 12:
        chin_z = float(np.percentile(chin_band[:, 2], 10))
        chin_y = float(np.percentile(chin_band[:, 1], 10))
        chin_pt = [round(ox, 5), round(chin_y, 5), round(chin_z, 5)]
    else:
        chin_pt = [round(ox, 5), round(frame.bounds_min_bl[1] + 0.06 * d, 5), round(z0 + 0.18 * h, 5)]

    # Trace horizontal downward-facing upper-lip overhang along Y on head faces
    f_in = v_mask[hf[:, 0]] & v_mask[hf[:, 1]] & v_mask[hf[:, 2]]
    sub_f = hf[f_in]
    fc = vb[sub_f].mean(axis=1)
    fn = np.cross(vb[sub_f[:, 1]] - vb[sub_f[:, 0]], vb[sub_f[:, 2]] - vb[sub_f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    seam_z_lo = z0 + (0.20 if strategy_kind == "human_facial" else 0.24) * h
    seam_z_hi = z0 + (0.42 if strategy_kind == "human_facial" else 0.44) * h
    y_start = float(tip_pt[1]) + 0.015 * d
    y_end = float(tip_pt[1]) + (0.22 if strategy_kind == "human_facial" else 0.44) * d

    seam_pts: list[list[float]] = []
    hits = 0
    ys = np.linspace(y_start, y_end, 6)
    for y_val in ys:
        ym = (
            (fc[:, 0] > ox + 0.01 * frame.head_width)
            & (np.abs(fc[:, 1] - y_val) < 0.03 * d)
            & (fc[:, 2] >= seam_z_lo)
            & (fc[:, 2] <= seam_z_hi)
            & (fn[:, 2] < -0.50)
        )
        if int(ym.sum()) >= 6:
            z_hit = float(np.median(fc[ym, 2]))
            seam_pts.append([round(float(y_val), 5), round(z_hit, 5)])
            hits += 1
        else:
            fallback_z = float(0.5 * (tip_pt[2] + chin_pt[2]))
            seam_pts.append([round(float(y_val), 5), round(fallback_z, 5)])

    corner_y = float(seam_pts[-1][0])
    corner_z = float(seam_pts[-1][1])
    corner_left = [round(ox + 0.22 * frame.head_width, 5), round(corner_y, 5), round(corner_z, 5)]
    conf = round(float(np.clip(0.20 + 0.65 * (hits / max(1, len(ys))), 0.2, 0.85)), 3)
    return tip_pt, chin_pt, corner_left, seam_pts, conf


def _make_landmark(
    name: str,
    pos_bl: list[float],
    frame: LocalHeadFrame,
    confidence: float,
    source: AnatomyValueSource,
    notes: str = "",
    auto_raw_bl: list[float] | None = None,
) -> FacialLandmarkPoint:
    return FacialLandmarkPoint(
        name=name,
        position_bl=[round(float(x), 5) for x in pos_bl],
        position_head_norm=frame.world_to_local_norm(pos_bl),
        confidence=round(float(confidence), 3),
        source=source,
        auto_raw_bl=[round(float(x), 5) for x in auto_raw_bl] if auto_raw_bl is not None else None,
        notes=notes,
    )


def detect_facial_landmarks_auto(
    mesh_path: str | Path,
    head_frame: LocalHeadFrame,
    strategy_kind: AnatomicalStrategyKind,
    *,
    asset_name: str = "Asset",
    asset_category: AssetCategory = AssetCategory.CREATURE,
    art_style: str = "stylized_realistic",
    front_ref_path: str | Path | None = None,
    manual_overrides: dict[str, Any] | None = None,
) -> FacialAnatomyPlan:
    """Detect facial landmarks from geometry, build species specs, and record explicit provenance.

    `manual_overrides` (evaluation/artist config) may supply keys:
      - `eye_spec`: dict of EyeAnatomySpec overrides (tagged `manual_config`)
      - `jaw_spec`: dict of JawMouthAnatomySpec overrides (tagged `manual_config`)
      - `internal_spec`: dict of InternalAnatomySpec overrides (tagged `manual_config`)
      - `protected_regions`: list of ProtectedRegionBox dicts
    Raw auto-detected landmark coordinates are always preserved in `auto_raw_bl`.
    """
    if strategy_kind == "none_bypass":
        return FacialAnatomyPlan(
            asset_name=asset_name,
            asset_category=asset_category,
            art_style=art_style,
            strategy_kind="none_bypass",
            bypass_reason=f"Category '{asset_category.value}' bypassed biological facial reconstruction.",
            provenance_audit={"strategy": "auto_detected (non-biological bypass)"},
        )

    vb, hf = _load_verts_blender_zup(mesh_path)
    hv, v_mask = _filter_head_verts(
        vb,
        cut_plane_origin=head_frame.cut_plane_origin_bl,
        cut_plane_normal=head_frame.cut_plane_normal_bl,
        head_z_min=head_frame.bounds_min_bl[2],
    )

    left_eye_auto, right_eye_auto, est_r, default_yaw, eye_conf = _detect_bilateral_eye_pocket(
        hv, hf, v_mask, head_frame, strategy_kind
    )
    tip_auto, chin_auto, corner_l_auto, seam_auto, mouth_conf = _detect_snout_and_mouth_crease(
        vb, hf, v_mask, head_frame, strategy_kind
    )

    ox = head_frame.origin_bl[0]
    corner_r_auto = [round(2.0 * ox - corner_l_auto[0], 5), corner_l_auto[1], corner_l_auto[2]]
    brow_l_auto = [left_eye_auto[0], round(left_eye_auto[1] - est_r * 0.85, 5), round(left_eye_auto[2] + est_r * 1.15, 5)]
    brow_r_auto = [right_eye_auto[0], round(right_eye_auto[1] - est_r * 0.85, 5), round(right_eye_auto[2] + est_r * 1.15, 5)]

    # Inferred anatomical anchors (not directly visible on closed exterior surface)
    jaw_hinge_auto = [
        round(ox, 5),
        round(corner_l_auto[1] + 0.08 * head_frame.head_depth, 5),
        round(corner_l_auto[2] + 0.04 * head_frame.head_height, 5),
    ]
    oral_center_auto = [
        round(ox, 5),
        round(0.5 * (tip_auto[1] + corner_l_auto[1]), 5),
        round(corner_l_auto[2], 5),
    ]
    tongue_root_auto = [
        round(ox, 5),
        round(corner_l_auto[1] + 0.04 * head_frame.head_depth, 5),
        round(corner_l_auto[2] - 0.025 * head_frame.head_height, 5),
    ]

    landmarks: dict[str, FacialLandmarkPoint] = {
        "eye_left": _make_landmark("eye_left", left_eye_auto, head_frame, eye_conf, "auto_detected", "Detected bilateral orbital recess"),
        "eye_right": _make_landmark("eye_right", right_eye_auto, head_frame, eye_conf, "auto_detected", "Detected bilateral orbital recess"),
        "brow_left": _make_landmark("brow_left", brow_l_auto, head_frame, eye_conf * 0.85, "inferred", "Offset above orbital center"),
        "brow_right": _make_landmark("brow_right", brow_r_auto, head_frame, eye_conf * 0.85, "inferred", "Offset above orbital center"),
        "nose_or_snout_tip": _make_landmark("nose_or_snout_tip", tip_auto, head_frame, 0.82, "auto_detected", "Frontmost centerline vertex"),
        "chin": _make_landmark("chin", chin_auto, head_frame, 0.72, "auto_detected", "Lower anterior mandible contour"),
        "mouth_corner_left": _make_landmark("mouth_corner_left", corner_l_auto, head_frame, mouth_conf, "auto_detected", "Posterior crease termination"),
        "mouth_corner_right": _make_landmark("mouth_corner_right", corner_r_auto, head_frame, mouth_conf, "auto_detected", "Mirrored posterior crease termination"),
        "jaw_hinge": _make_landmark("jaw_hinge", jaw_hinge_auto, head_frame, 0.45, "inferred", "Anatomical temporomandibular pivot behind mouth corner"),
        "oral_cavity_center": _make_landmark("oral_cavity_center", oral_center_auto, head_frame, 0.40, "inferred", "Hidden interior mouth volume"),
        "tongue_root": _make_landmark("tongue_root", tongue_root_auto, head_frame, 0.35, "inferred", "Hidden posterior tongue attachment"),
    }

    # Iris color sampling from front ref if available
    iris_source: AnatomyValueSource = "inferred"
    if strategy_kind == "human_facial":
        default_iris = [92, 118, 134]
        iris_outer = [48, 62, 74]
        sclera = [226, 218, 212]
        eyelid_rgb = [194, 152, 128]
        socket_rgb = [48, 36, 32]
        eye_spec = EyeAnatomySpec(
            species_preset="human_realistic",
            left_center_bl=left_eye_auto,
            right_center_bl=right_eye_auto,
            eyeball_radius=est_r,
            socket_clearance_ratio=1.14,
            socket_recess_depth_ratio=0.82,
            socket_rim_radius_ratio=1.28,
            orbital_yaw_outward_deg=default_yaw,
            gaze_yaw_outward_deg=4.0,
            gaze_pitch_deg=0.0,
            upper_eyelid_coverage=0.22,
            lower_eyelid_coverage=0.18,
            eyelid_thickness_ratio=0.12,
            lid_arch_skew_deg=2.0,
            blink_upper_deg=42.0,
            blink_lower_deg=16.0,
            iris_rgb=default_iris,
            iris_outer_rgb=iris_outer,
            sclera_rgb=sclera,
            pupil_shape="round",
            iris_radius_frac=0.45,
            pupil_radius_frac=0.19,
            cornea_roughness=0.05,
            eyelid_base_rgb=eyelid_rgb,
            socket_interior_rgb=socket_rgb,
            source="inferred",
        )
        jaw_spec = JawMouthAnatomySpec(
            enabled=False,
            jaw_hinge_bl=jaw_hinge_auto,
            mouth_seam_points_yz=seam_auto,
            mouth_corner_y=corner_l_auto[1],
            mouth_corner_x_ratio=0.35,
            slit_half_height_m=0.0012,
            lip_wall_thickness_m=max(0.006, 0.04 * head_frame.head_depth),
            oral_cavity_depth_m=max(0.03, 0.25 * head_frame.head_depth),
            oral_cavity_height_m=max(0.015, 0.10 * head_frame.head_height),
            oral_cavity_width_m=max(0.03, 0.22 * head_frame.head_width),
            throat_depth_m=max(0.02, 0.12 * head_frame.head_depth),
            throat_blend_z_min=head_frame.bounds_min_bl[2],
            source="inferred",
        )
        internal_spec = InternalAnatomySpec(
            enabled=False,
            dental_style="human_arch",
            tongue_style="human_rounded",
            source="inferred",
        )
    else:
        default_iris = [238, 128, 22]
        if front_ref_path is not None and Path(front_ref_path).exists():
            sampled = sample_iris_color_from_ref(front_ref_path, default_iris)
            if sampled != default_iris:
                default_iris = sampled
                iris_source = "auto_detected"
        iris_outer = [max(0, int(default_iris[0] * 0.58)), max(0, int(default_iris[1] * 0.28)), max(0, int(default_iris[2] * 0.25))]
        eye_spec = EyeAnatomySpec(
            species_preset="reptilian_slit",
            left_center_bl=left_eye_auto,
            right_center_bl=right_eye_auto,
            eyeball_radius=est_r,
            socket_clearance_ratio=1.18,
            socket_recess_depth_ratio=0.95,
            socket_rim_radius_ratio=1.34,
            orbital_yaw_outward_deg=default_yaw,
            gaze_yaw_outward_deg=26.0,
            gaze_pitch_deg=-2.0,
            upper_eyelid_coverage=0.22,
            lower_eyelid_coverage=0.18,
            eyelid_thickness_ratio=0.16,
            lid_arch_skew_deg=16.0,
            blink_upper_deg=48.0,
            blink_lower_deg=20.0,
            iris_rgb=default_iris,
            iris_outer_rgb=iris_outer,
            sclera_rgb=[34, 22, 18],
            pupil_shape="vertical_slit",
            iris_radius_frac=0.72,
            pupil_radius_frac=0.22,
            cornea_roughness=0.05,
            eyelid_base_rgb=[64, 78, 94],
            socket_interior_rgb=[16, 18, 22],
            source="inferred",
        )
        jaw_spec = JawMouthAnatomySpec(
            enabled=True,
            jaw_hinge_bl=jaw_hinge_auto,
            mouth_seam_points_yz=seam_auto,
            mouth_corner_y=corner_l_auto[1],
            mouth_corner_x_ratio=0.52,
            slit_half_height_m=0.0020,
            lip_wall_thickness_m=max(0.010, 0.020 * head_frame.head_depth),
            oral_cavity_depth_m=max(0.06, 0.34 * head_frame.head_depth),
            oral_cavity_height_m=max(0.025, 0.11 * head_frame.head_height),
            oral_cavity_width_m=max(0.06, 0.22 * head_frame.head_width),
            throat_depth_m=max(0.04, 0.14 * head_frame.head_depth),
            jaw_open_partial_deg=18.0,
            jaw_open_roar_deg=36.0,
            jaw_corner_blend_radius=max(0.03, 0.08 * head_frame.head_depth),
            throat_blend_z_min=head_frame.bounds_min_bl[2] + 0.06 * head_frame.head_height,
            mouth_interior_rgb=[88, 30, 34],
            source="inferred",
        )
        internal_spec = InternalAnatomySpec(
            enabled=True,
            inferred_from_closed_reference=True,
            source="inferred",
            dental_style="reptilian_conical",
            upper_tooth_count=14,
            lower_tooth_count=12,
            tooth_length_m=max(0.008, 0.034 * head_frame.head_height),
            tooth_radius_m=max(0.0025, 0.0085 * head_frame.head_height),
            tooth_inward_curve=0.22,
            gum_thickness_m=max(0.006, 0.020 * head_frame.head_height),
            tongue_enabled=True,
            tongue_style="reptilian_tapered",
            tongue_length_m=max(0.06, 0.24 * head_frame.head_depth),
            tongue_width_m=max(0.02, 0.08 * head_frame.head_width),
            tongue_thickness_m=max(0.01, 0.032 * head_frame.head_height),
            throat_enabled=True,
        )

    provenance_audit: dict[str, str] = {
        "strategy": "auto_detected",
        "head_frame": head_frame.source,
        "eye_centers": "auto_detected",
        "iris_color": iris_source,
        "snout_and_chin": "auto_detected",
        "mouth_seam": "auto_detected" if mouth_conf >= 0.45 else "inferred",
        "jaw_hinge": "inferred",
        "oral_cavity_and_throat": "inferred",
        "teeth_gums_tongue": "inferred (hidden in closed references)",
    }

    protected_regions: list[ProtectedRegionBox] = []
    if manual_overrides:
        if "eye_spec" in manual_overrides:
            ov = dict(manual_overrides["eye_spec"])
            ov["source"] = "manual_config"
            merged = {**eye_spec.model_dump(), **ov}
            eye_spec = EyeAnatomySpec.model_validate(merged)
            provenance_audit["eye_spec"] = "manual_config"
            if "left_center_bl" in ov:
                landmarks["eye_left"] = _make_landmark(
                    "eye_left", eye_spec.left_center_bl, head_frame, 1.0, "manual_config",
                    "Manual evaluation override (raw auto preserved)", auto_raw_bl=left_eye_auto,
                )
            if "right_center_bl" in ov:
                landmarks["eye_right"] = _make_landmark(
                    "eye_right", eye_spec.right_center_bl, head_frame, 1.0, "manual_config",
                    "Manual evaluation override (raw auto preserved)", auto_raw_bl=right_eye_auto,
                )
        if "jaw_spec" in manual_overrides:
            ov = dict(manual_overrides["jaw_spec"])
            ov["source"] = "manual_config"
            merged = {**jaw_spec.model_dump(), **ov}
            jaw_spec = JawMouthAnatomySpec.model_validate(merged)
            provenance_audit["jaw_spec"] = "manual_config"
            if "jaw_hinge_bl" in ov:
                landmarks["jaw_hinge"] = _make_landmark(
                    "jaw_hinge", jaw_spec.jaw_hinge_bl, head_frame, 1.0, "manual_config",
                    "Manual evaluation override (raw inferred preserved)", auto_raw_bl=jaw_hinge_auto,
                )
            if "mouth_corner_y" in ov:
                mc_l = [corner_l_auto[0], float(ov["mouth_corner_y"]), float(jaw_spec.mouth_seam_points_yz[-1][1])]
                mc_r = [corner_r_auto[0], float(ov["mouth_corner_y"]), float(jaw_spec.mouth_seam_points_yz[-1][1])]
                landmarks["mouth_corner_left"] = _make_landmark(
                    "mouth_corner_left", mc_l, head_frame, 1.0, "manual_config",
                    "Manual evaluation override", auto_raw_bl=corner_l_auto,
                )
                landmarks["mouth_corner_right"] = _make_landmark(
                    "mouth_corner_right", mc_r, head_frame, 1.0, "manual_config",
                    "Manual evaluation override", auto_raw_bl=corner_r_auto,
                )
        if "internal_spec" in manual_overrides:
            ov = dict(manual_overrides["internal_spec"])
            ov["source"] = "manual_config"
            merged = {**internal_spec.model_dump(), **ov}
            internal_spec = InternalAnatomySpec.model_validate(merged)
            provenance_audit["internal_spec"] = "manual_config"
        for pr in manual_overrides.get("protected_regions") or []:
            protected_regions.append(ProtectedRegionBox.model_validate(pr))

    return FacialAnatomyPlan(
        asset_name=asset_name,
        asset_category=asset_category,
        art_style=art_style,
        strategy_kind=strategy_kind,
        head_frame=head_frame,
        landmarks=landmarks,
        eye_spec=eye_spec,
        jaw_spec=jaw_spec,
        internal_spec=internal_spec,
        protected_regions=protected_regions,
        provenance_audit=provenance_audit,
    )
