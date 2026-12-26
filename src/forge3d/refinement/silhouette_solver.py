"""Multi-view deterministic silhouette-to-geometry correction solver (Milestone 4B).

Combines aligned reference masks, distance-transform magnitudes, camera projection matrices,
and 16-bit depth visibility maps to build safe, scale-relative DeformationMaskSpec + 3D
control anchors. Rejects conflicting multi-view evidence and unconstrained single-view edits.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from forge3d.inspection.comparison import (
    _transform_mask_isotropic,
    extract_foreground_mask,
)
from forge3d.inspection.geometry import load_combined_raw_mesh
from forge3d.inspection.regions import gltf_to_blender
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    ReferenceComparisonSummary,
    ViewComparisonResult,
)
from forge3d.refinement.schemas import (
    DefectCluster,
    DeformationControlPoint,
    DeformationMaskSpec,
    FalloffProfile,
    ProtectedRegionSpec,
    SilhouetteCorrectionPlan,
)

logger = logging.getLogger(__name__)

# Canonical camera viewing axes in Blender Z-up space (pointing camera -> subject)
_VIEW_FWD: dict[str, np.ndarray] = {
    "front": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "back": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "left": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "right": np.array([1.0, 0.0, 0.0], dtype=np.float64),
}


def _aabb_intersects(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, eps: float = 1e-4) -> bool:
    return bool(np.all(a1 >= b0 - eps) and np.all(b1 >= a0 - eps))


def _project_blender_to_view_px(
    pts_bl: np.ndarray,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    vr: ViewComparisonResult,
    ref_h: int,
    ref_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rx, ry, z_cam) mapping Blender world points into registered reference pixel coords."""
    hom = np.hstack((pts_bl * n_scale + n_offset, np.ones((len(pts_bl), 1), dtype=np.float64)))
    vm = np.asarray(cam["view_matrix"], dtype=np.float64)
    pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
    cam_pts = (vm @ hom.T).T
    clip = (pm @ cam_pts.T).T
    w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
    u_ren = (clip[:, 0] / w + 1.0) * 0.5
    v_ren = (1.0 - clip[:, 1] / w) * 0.5
    ren_res = float(cam.get("resolution", 512))
    rx = u_ren * ren_res * vr.registration.scale + vr.registration.tx
    ry = v_ren * ren_res * vr.registration.scale + vr.registration.ty
    return rx, ry, -cam_pts[:, 2]


def _extract_view_displacement_estimate(
    vr: ViewComparisonResult,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    bbox_norm: list[float],
    mode_sign: int,  # +1 = missing (push OUT toward ref), -1 = excess (pull IN toward ref)
    ren_res: int,
) -> dict[str, Any] | None:
    """Compute world-space lateral displacement vector & magnitude from one aligned view."""
    ref_p = Path(vr.reference_path)
    sil_p = Path(vr.silhouette_path or vr.render_path)
    if not ref_p.exists() or not sil_p.exists():
        return None
    ref_m = extract_foreground_mask(ref_p)
    ren_m = extract_foreground_mask(sil_p)
    rh, rw = ref_m.shape
    aligned = _transform_mask_isotropic(ren_m, vr.registration.scale, vr.registration.tx, vr.registration.ty, rh, rw)

    bx0, by0, bx1, by1 = bbox_norm
    rx0 = max(0, int((bx0 - 0.03) * rw))
    ry0 = max(0, int((by0 - 0.03) * rh))
    rx1 = min(rw, int((bx1 + 0.03) * rw) + 1)
    ry1 = min(rh, int((by1 + 0.03) * rh) + 1)
    roi = np.zeros((rh, rw), dtype=bool)
    roi[ry0:ry1, rx0:rx1] = True

    diff = (ref_m & (~aligned) & roi) if mode_sign > 0 else (aligned & (~ref_m) & roi)
    px_cnt = int(np.sum(diff))
    if px_cnt < 12:
        return None

    # Signed Euclidean distance transform + gradients for exact local boundary-normal direction
    if mode_sign > 0:
        # Missing: push from nearest rendered silhouette boundary outward to far edge of missing region
        dt_map = cv2.distanceTransform((~aligned).astype(np.uint8), cv2.DIST_L2, 5)
        gx = cv2.Sobel(dt_map, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt_map, cv2.CV_64F, 0, 1, ksize=3)
        sgn_grad = 1.0
    else:
        # Excess: pull inward toward nearest reference silhouette boundary (-grad(dist outside ref))
        dt_map = cv2.distanceTransform((~ref_m).astype(np.uint8), cv2.DIST_L2, 5)
        gx = cv2.Sobel(dt_map, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt_map, cv2.CV_64F, 0, 1, ksize=3)
        sgn_grad = -1.0

    dists_px = dt_map[diff]
    if len(dists_px) == 0:
        return None
    shift_px = float(np.percentile(dists_px, 90))
    if shift_px < 1.0:
        return None

    # Convert reference pixel shift -> world meters via ortho_scale / (resolution * reg.scale * norm.scale)
    ortho_scale = float(cam.get("ortho_scale", 1.28))
    world_per_px = ortho_scale / max(1e-5, ren_res * max(0.05, vr.registration.scale) * n_scale)
    shift_world = shift_px * world_per_px

    # Compute DT-weighted unit gradient direction & radial coherence across diff pixels
    ys, xs = np.nonzero(diff)
    cx_d, cy_d = float(np.mean(xs)), float(np.mean(ys))
    gxv = sgn_grad * gx[ys, xs]
    gyv = sgn_grad * gy[ys, xs]
    gn = np.hypot(gxv, gyv)
    valid_g = gn > 1e-4
    radial_coherence = 1.0
    vx_img = vy_img = 0.0
    if np.any(valid_g):
        ux = gxv[valid_g] / gn[valid_g]
        uy = gyv[valid_g] / gn[valid_g]
        radial_coherence = float(np.hypot(float(np.mean(ux)), float(np.mean(uy))))
        gw = np.maximum(0.5, dists_px[valid_g])
        mx = float(np.sum(ux * gw) / np.sum(gw))
        my = float(np.sum(uy * gw) / np.sum(gw))
        mn = float(np.hypot(mx, my))
        if mn > 1e-4:
            vx_img = mx / mn
            vy_img = my / mn

    if abs(vx_img) < 1e-4 and abs(vy_img) < 1e-4:
        # Fallback to band centroid only if DT gradient is degenerate
        band = np.zeros((rh, rw), dtype=bool)
        band[max(0, int(ys.min())):min(rh, int(ys.max()) + 1), :] = True
        body_ref = (ref_m & band) if np.any(ref_m & band) else ref_m
        by_s, bx_s = np.nonzero(body_ref)
        if len(bx_s) == 0:
            return None
        vx_img = cx_d - float(np.mean(bx_s))
        vy_img = cy_d - float(np.mean(by_s))
        vnorm = float(np.hypot(vx_img, vy_img))
        if vnorm < 1e-4:
            return None
        vx_img /= vnorm
        vy_img /= vnorm
        if mode_sign < 0:
            vx_img = -vx_img
            vy_img = -vy_img

    # Map image (right, down) axes into Blender world axes using camera matrix_world
    mw = np.asarray(cam["matrix_world"], dtype=np.float64)
    cam_right = mw[:3, 0]
    cam_up = mw[:3, 1]
    dir_w = cam_right * vx_img + cam_up * (-vy_img)
    dn = float(np.linalg.norm(dir_w))
    if dn < 1e-6:
        return None
    dir_w = dir_w / dn

    return {
        "view": vr.view,
        "pixel_count": px_cnt,
        "shift_px": shift_px,
        "shift_world": shift_world,
        "world_per_px": world_per_px,
        "dir_world": dir_w,
        "dir_img": (vx_img, vy_img),
        "radial_coherence": radial_coherence,
        "dt_map": dt_map,
        "gx": sgn_grad * gx,
        "gy": sgn_grad * gy,
        "diff_mask": diff,
        "ref_mask": ref_m,
        "aligned_mask": aligned,
        "diff_centroid_px": (cx_d, cy_d),
        "diff_bbox_px": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
    }


def _extract_visible_anchor_vertices(
    verts_bl: np.ndarray,
    faces: np.ndarray,
    view_est: dict[str, Any],
    vr: ViewComparisonResult,
    cam: dict[str, Any],
    n_scale: float,
    n_offset: np.ndarray,
    mode_sign: int,
    diag_world: float,
    comb_dir_world: np.ndarray,
    max_displacement_world: float,
    max_anchors: int = 12,
) -> tuple[np.ndarray, np.ndarray, list[list[float]] | None]:
    """Select visible surface vertices & per-anchor local displacement vectors (pure NumPy, zero SciPy)."""
    rh, rw = view_est["ref_mask"].shape
    rx, ry, _zc = _project_blender_to_view_px(verts_bl, cam, n_scale, n_offset, vr, rh, rw)
    x0, y0, x1, y1 = view_est["diff_bbox_px"]
    pad = max(6, int(0.03 * max(rh, rw)))
    ix = np.clip(np.round(rx).astype(np.int64), 0, rw - 1)
    iy = np.clip(np.round(ry).astype(np.int64), 0, rh - 1)

    in_bbox = (rx >= x0 - pad) & (rx <= x1 + pad) & (ry >= y0 - pad) & (ry <= y1 + pad)
    diff_m = view_est["diff_mask"]
    if mode_sign < 0:
        # Excess: sample strictly INSIDE diff_mask (no dilation into unaffected ref_mask!)
        cand_idx = np.flatnonzero(in_bbox & diff_m[iy, ix])
        if len(cand_idx) == 0:
            dil = cv2.dilate(diff_m.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 127
            cand_idx = np.flatnonzero(in_bbox & dil[iy, ix])
    else:
        # Missing: pick rendered silhouette vertices immediately adjacent to the missing region
        dil = cv2.dilate(diff_m.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
        cand_idx = np.flatnonzero(in_bbox & dil[iy, ix] & view_est["aligned_mask"][iy, ix])

    if len(cand_idx) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), None

    pts = verts_bl[cand_idx]
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    aabb = [[round(float(x), 5) for x in bmin], [round(float(x), 5) for x in bmax]]

    # Sample up to max_anchors spread smoothly along longest axis
    dims = bmax - bmin
    long_ax = int(np.argmax(dims))
    order = np.argsort(pts[:, long_ax])
    if len(order) > max_anchors:
        pick = np.linspace(0, len(order) - 1, max_anchors, dtype=int)
        sel_idx = cand_idx[order[pick]]
    else:
        sel_idx = cand_idx[order]

    mw = np.asarray(cam["matrix_world"], dtype=np.float64)
    cam_right = mw[:3, 0]
    cam_up = mw[:3, 1]
    dt_map = view_est["dt_map"]
    gx = view_est["gx"]
    gy = view_est["gy"]
    world_per_px = float(view_est["world_per_px"])
    vx_i, vy_i = view_est["dir_img"]
    max_gap_px = float(view_est["shift_px"]) * 1.15
    min_mag = 0.004 * diag_world

    anchors_list: list[np.ndarray] = []
    disps_list: list[np.ndarray] = []
    for vi in sel_idx.tolist():
        px_x = int(ix[vi])
        px_y = int(iy[vi])
        if mode_sign < 0:
            local_px = float(dt_map[px_y, px_x])
            gxv = float(gx[px_y, px_x])
            gyv = float(gy[px_y, px_x])
            gn = float(np.hypot(gxv, gyv))
            if gn > 1e-4:
                dw_dir = cam_right * (gxv / gn) + cam_up * (-(gyv / gn))
                dwn = float(np.linalg.norm(dw_dir))
                dw_dir = (dw_dir / dwn) if dwn > 1e-6 else comb_dir_world
            else:
                dw_dir = comb_dir_world
            mag = min(max_displacement_world, local_px * world_per_px)
            dvec = dw_dir * mag
        else:
            # March 1px steps from rendered edge through diff_mask to measure local gap width
            fx = float(rx[vi])
            fy = float(ry[vi])
            gap_px = 0.0
            entered = False
            max_steps = max(4, int(math.ceil(max_gap_px)) + 8)
            for s in range(1, max_steps + 1):
                sx = int(round(fx + vx_i * s))
                sy = int(round(fy + vy_i * s))
                if sx < 0 or sx >= rw or sy < 0 or sy >= rh:
                    break
                if diff_m[sy, sx]:
                    entered = True
                    gap_px = float(s)
                elif entered:
                    break
            gap_px = min(gap_px, max_gap_px)
            mag = min(max_displacement_world, gap_px * world_per_px)
            dvec = comb_dir_world * mag

        if mag >= min_mag:
            anchors_list.append(verts_bl[vi])
            disps_list.append(dvec)

    if not anchors_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), None
    return np.asarray(anchors_list, dtype=np.float64), np.asarray(disps_list, dtype=np.float64), aabb


def check_multiview_displacement_conflict(
    view_estimates: list[dict[str, Any]],
    diag_world: float,
) -> tuple[bool, list[str]]:
    """Detect conflicting displacement directions across multiple views (conservative rejection)."""
    if len(view_estimates) < 2:
        return False, []
    reasons: list[str] = []
    min_mag = 0.008 * max(diag_world, 1e-4)
    for i in range(len(view_estimates)):
        ei = view_estimates[i]
        if ei["shift_world"] < min_mag:
            continue
        di = ei["dir_world"]
        for j in range(i + 1, len(view_estimates)):
            ej = view_estimates[j]
            if ej["shift_world"] < min_mag:
                continue
            dj = ej["dir_world"]
            dot = float(np.dot(di, dj))
            if dot < -0.25:
                reasons.append(f"conflicting_multiview_evidence:{ei['view']}_vs_{ej['view']}(dot={dot:.2f})")
    return (len(reasons) > 0), reasons


def build_silhouette_correction_plan(
    *,
    cluster: DefectCluster,
    mesh_path: str | Path,
    render_result: InspectionRenderResult | None,
    comparison: ReferenceComparisonSummary | None,
    protected_regions: list[ProtectedRegionSpec] | None = None,
    max_displacement_norm: float = 0.10,
    require_multiview: bool = True,
) -> SilhouetteCorrectionPlan:
    """Build a multi-view constrained geometric silhouette deformation plan from CV evidence."""
    dcls = cluster.defect_class
    pview = cluster.primary_view
    if render_result is None or comparison is None or not pview:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["missing_render_or_comparison"],
        )
    if not render_result.cameras_json_path.exists():
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["missing_cameras_json"],
        )

    cam_data = json.loads(render_result.cameras_json_path.read_text(encoding="utf-8"))
    norm = cam_data.get("normalization", {})
    n_scale = float(norm.get("scale", 1.0))
    n_offset = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    cams = cam_data.get("cameras") or {}

    if dcls in ("missing_silhouette", "silhouette_dent"):
        mode_sign = +1
    elif dcls in ("excess_silhouette", "silhouette_protrusion", "duplicated_asymmetry", "unintentional_symmetry"):
        mode_sign = -1
    else:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=[f"defect_class_not_deform_eligible:{dcls}"],
        )

    # Check ALL available views where the cluster has a bbox OR opposite view exists
    bboxes = dict(cluster.bboxes_by_view)
    if pview not in bboxes and cluster.bbox_2d_norm is not None:
        bboxes[pview] = list(cluster.bbox_2d_norm)
    # Mirror bbox horizontally when checking opposite orthographic view so conflicts are always caught!
    opp_map = {"front": "back", "back": "front", "left": "right", "right": "left"}
    if pview in bboxes and pview in opp_map:
        ov = opp_map[pview]
        if ov not in bboxes:
            x0, y0, x1, y1 = bboxes[pview]
            bboxes[ov] = [max(0.0, 1.0 - x1), y0, min(1.0, 1.0 - x0), y1]

    view_ests: list[dict[str, Any]] = []
    for vw, bbox in bboxes.items():
        vr = next((v for v in comparison.views if v.view == vw), None)
        cam = cams.get(vw)
        if vr is None or cam is None:
            continue
        if str(cam.get("camera_type", "ORTHO")).upper() != "ORTHO":
            return SilhouetteCorrectionPlan(
                safe=False, defect_class=dcls, primary_view=pview,
                decline_reasons=["non_orthographic_camera"],
            )
        est = _extract_view_displacement_estimate(
            vr, cam, n_scale, n_offset, bbox, mode_sign, int(cam.get("resolution", render_result.resolution))
        )
        if est is not None:
            view_ests.append(est)

    # Also detect opposite-sign conflict on the SAME region (e.g. front says EXCESS while back says MISSING!)
    opp_sign_ests: list[dict[str, Any]] = []
    for vw, bbox in bboxes.items():
        vr = next((v for v in comparison.views if v.view == vw), None)
        cam = cams.get(vw)
        if vr is None or cam is None:
            continue
        o_est = _extract_view_displacement_estimate(
            vr, cam, n_scale, n_offset, bbox, -mode_sign, int(cam.get("resolution", render_result.resolution))
        )
        if o_est is not None and o_est["pixel_count"] >= 40:
            opp_sign_ests.append(o_est)

    verts_gltf, faces, _oc, _mats = load_combined_raw_mesh(Path(mesh_path))
    if len(verts_gltf) == 0 or len(faces) == 0:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["empty_candidate_mesh"],
        )
    verts_bl = gltf_to_blender(verts_gltf)
    diag_world = max(1e-5, float(np.linalg.norm(verts_bl.max(axis=0) - verts_bl.min(axis=0))))

    if not view_ests:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            decline_reasons=["no_measurable_silhouette_discrepancy"],
        )

    # Conflict check 1: opposing push/pull signs across different viewpoints
    # Only flag opposite-sign conflict when view e_neg does NOT agree with e_pos on mode_sign
    # (allows shifted shapes like a displaced tail where both front & back show the same missing+excess pair).
    same_sign_by_view = {e["view"]: int(e["pixel_count"]) for e in view_ests}
    for e_pos in view_ests:
        for e_neg in opp_sign_ests:
            if e_pos["view"] != e_neg["view"]:
                ratio = float(e_neg["pixel_count"]) / float(max(1, e_pos["pixel_count"]))
                same_in_neg_view = same_sign_by_view.get(e_neg["view"], 0)
                if ratio >= 0.35 and (
                    e_neg["view"] not in same_sign_by_view
                    or float(e_neg["pixel_count"]) > 1.5 * float(same_in_neg_view)
                ):
                    return SilhouetteCorrectionPlan(
                        safe=False, defect_class=dcls, primary_view=pview,
                        corroborating_views=[e["view"] for e in view_ests],
                        conflict_detected=True,
                        decline_reasons=[
                            f"conflicting_multiview_evidence:{e_pos['view']}_vs_{e_neg['view']}_opposite_sign"
                        ],
                    )

    # Check perpendicular views in the same vertical band to detect radial / circumferential bloat
    perp_ests: list[dict[str, Any]] = []
    perp_views = ("left", "right") if pview in ("front", "back") else ("front", "back")
    if pview in bboxes:
        _bx0, by0, _bx1, by1 = bboxes[pview]
        band_bbox = [0.0, by0, 1.0, by1]
        for pv in perp_views:
            vr_p = next((v for v in comparison.views if v.view == pv), None)
            cam_p = cams.get(pv)
            if vr_p is None or cam_p is None or str(cam_p.get("camera_type", "ORTHO")).upper() != "ORTHO":
                continue
            p_est_side = _extract_view_displacement_estimate(
                vr_p, cam_p, n_scale, n_offset, band_bbox, mode_sign, int(cam_p.get("resolution", render_result.resolution))
            )
            if (
                p_est_side is not None
                and p_est_side["pixel_count"] >= 120
                and p_est_side["shift_world"] >= 0.012 * diag_world
            ):
                perp_ests.append(p_est_side)

    # Conflict check 2: opposing 3D displacement vectors across corroborating views
    has_conflict, conf_reasons = check_multiview_displacement_conflict(view_ests, diag_world)
    if has_conflict:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=[e["view"] for e in view_ests],
            conflict_detected=True,
            decline_reasons=conf_reasons,
        )

    # Require >=2 corroborating views unless explicitly allowed (conservative default!)
    corrob_views = [e["view"] for e in view_ests]
    if require_multiview and len(corrob_views) < 2:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["single_view_unconstrained_depth"],
        )

    # Primary view estimate & radial/circumferential bloat detection
    p_est = next((e for e in view_ests if e["view"] == pview), view_ests[0])
    is_radial = (len(perp_ests) >= 2) or (float(p_est.get("radial_coherence", 1.0)) < 0.55)

    # Combine displacement vector & magnitude weighted by discrepancy pixel count
    tot_w = sum(float(e["pixel_count"]) for e in view_ests)
    comb_dir = sum(e["dir_world"] * float(e["pixel_count"]) for e in view_ests) / max(1.0, tot_w)
    dn = float(np.linalg.norm(comb_dir))
    if dn < 1e-6:
        if is_radial:
            comb_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            return SilhouetteCorrectionPlan(
                safe=False, defect_class=dcls, primary_view=pview,
                corroborating_views=corrob_views,
                decline_reasons=["degenerate_combined_direction"],
            )
    else:
        comb_dir = comb_dir / dn
    mean_shift_world = sum(float(e["shift_world"]) * float(e["pixel_count"]) for e in view_ests) / max(1.0, tot_w)
    shift_norm = min(float(max_displacement_norm), mean_shift_world / diag_world)
    clamped_shift_world = shift_norm * diag_world

    # Extract visible surface anchors & per-anchor local displacements from primary view
    p_vr = next(v for v in comparison.views if v.view == p_est["view"])
    anchors, local_disps, target_aabb = _extract_visible_anchor_vertices(
        verts_bl, faces, p_est, p_vr, cams[p_est["view"]], n_scale, n_offset, mode_sign,
        diag_world, comb_dir, max_displacement_world=float(max_displacement_norm) * diag_world,
    )
    if len(anchors) == 0 or target_aabb is None:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["no_visible_surface_anchors"],
        )

    # Check if all target anchors sit inside hard-locked protected regions
    editable_anchors: list[np.ndarray] = []
    editable_disps: list[np.ndarray] = []
    prot_boxes = [p.bounds_3d_blender for p in (protected_regions or []) if len(p.bounds_3d_blender) == 2]
    for ap, dv in zip(anchors, local_disps):
        in_prot = False
        for pb in prot_boxes:
            b0 = np.minimum(np.asarray(pb[0]), np.asarray(pb[1]))
            b1 = np.maximum(np.asarray(pb[0]), np.asarray(pb[1]))
            if bool(np.all(ap >= b0 - 1e-4) and np.all(ap <= b1 + 1e-4)):
                in_prot = True
                break
        if not in_prot:
            editable_anchors.append(ap)
            editable_disps.append(dv)
    if not editable_anchors:
        return SilhouetteCorrectionPlan(
            safe=False, defect_class=dcls, primary_view=pview,
            corroborating_views=corrob_views,
            decline_reasons=["target_fully_protected"],
        )

    ed_arr = np.asarray(editable_anchors, dtype=np.float64)
    dv_arr = np.asarray(editable_disps, dtype=np.float64)
    dv_mags = np.linalg.norm(dv_arr, axis=1)
    max_local_d = max(1e-6, float(np.max(dv_mags)))

    if is_radial:
        # Radial/circumferential bloat (e.g., incorrect taper, swollen curved horn) -> normal_push_pull
        all_radial_shifts = [float(e["shift_world"]) for e in view_ests] + [float(e["shift_world"]) for e in perp_ests]
        med_shift_norm = min(float(max_displacement_norm), float(np.median(all_radial_shifts)) / diag_world)
        signed_disp_norm = round(float(mode_sign) * med_shift_norm, 5)
        t_min = ed_arr.min(axis=0)
        t_max = ed_arr.max(axis=0)
        # Span around the affected band (keep tight so base/head protected boxes stay untouched)
        falloff_norm = float(np.clip(0.08, 0.05, 0.12))
        plan_mode = "normal_push_pull"
        core_seeds = ed_arr
        target_box_bl = [
            [round(float(x), 5) for x in t_min - 0.01 * diag_world],
            [round(float(x), 5) for x in t_max + 0.01 * diag_world],
        ]
        notes = [
            f"mode=normal_push_pull(radial, perp={len(perp_ests)}, coh={p_est.get('radial_coherence', 1.0):.2f})",
            f"views={','.join(corrob_views)}",
            f"signed_shift_norm={signed_disp_norm:.4f}",
            f"falloff_norm={falloff_norm:.4f}",
        ]
        out_disp_norm = signed_disp_norm
        ctrl_pts: list[DeformationControlPoint] = []
    else:
        # Directional bulge, dent, protrusion, tail bend -> contour_pull with per-anchor local displacements
        core_mask = dv_mags >= 0.35 * max_local_d
        core_seeds = ed_arr[core_mask] if np.any(core_mask) else ed_arr
        t_min = core_seeds.min(axis=0)
        t_max = core_seeds.max(axis=0)
        span_norm = float(np.linalg.norm(t_max - t_min)) / diag_world
        falloff_norm = float(np.clip(max(span_norm * 0.45, shift_norm * 1.35), 0.05, 0.14))
        plan_mode = "contour_pull"
        target_box_bl = [
            [round(float(x), 5) for x in t_min - 0.005 * diag_world],
            [round(float(x), 5) for x in t_max + 0.005 * diag_world],
        ]
        # Cross-view projection sanity check: verify moving anchors outward won't exit ref_mask in perpendicular views
        moved_pts = ed_arr + dv_arr
        notes = [
            f"mode=contour_pull(coh={p_est.get('radial_coherence', 1.0):.2f})",
            f"views={','.join(corrob_views)}",
            f"shift_norm={shift_norm:.4f}",
            f"falloff_norm={falloff_norm:.4f}",
        ]
        if mode_sign > 0:
            for vw in ("front", "back", "left", "right"):
                if vw == p_est["view"] or vw not in cams:
                    continue
                vr_c = next((v for v in comparison.views if v.view == vw), None)
                if vr_c is None or not Path(vr_c.reference_path).exists():
                    continue
                ref_c = extract_foreground_mask(Path(vr_c.reference_path))
                rc_h, rc_w = ref_c.shape
                rx_m, ry_m, _ = _project_blender_to_view_px(moved_pts, cams[vw], n_scale, n_offset, vr_c, rc_h, rc_w)
                ix_m = np.clip(np.round(rx_m).astype(np.int64), 0, rc_w - 1)
                iy_m = np.clip(np.round(ry_m).astype(np.int64), 0, rc_h - 1)
                ref_dil = cv2.dilate(ref_c.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
                outside_frac = float(np.mean(~ref_dil[iy_m, ix_m]))
                if outside_frac > 0.35 and vw not in corrob_views:
                    return SilhouetteCorrectionPlan(
                        safe=False, defect_class=dcls, primary_view=pview,
                        corroborating_views=corrob_views,
                        conflict_detected=True,
                        decline_reasons=[f"conflicting_multiview_evidence:projection_exits_ref_{vw}({outside_frac:.2f})"],
                    )
        out_disp_norm = round(shift_norm, 5)
        ctrl_pts = [
            DeformationControlPoint(
                position_blender=[round(float(x), 5) for x in ap],
                displacement_blender=[round(float(x), 5) for x in dv],
                radius_norm=round(max(0.05, falloff_norm * 0.85), 4),
            )
            for ap, dv in zip(ed_arr, dv_arr)
        ]

    mask_spec = DeformationMaskSpec(
        target_bounds_blender=target_box_bl,
        target_seed_points_blender=[[round(float(x), 5) for x in ap] for ap in core_seeds],
        falloff_radius_norm=round(falloff_norm, 4),
        falloff_profile=FalloffProfile.SMOOTHSTEP,
        protected_bounds_blender=prot_boxes,
        respect_component_boundaries=True,
        preserve_sharp_edges=True,
        preserve_material_boundaries=True,
        preserve_uv_seams=True,
        preserve_thin_features=True,
    )
    return SilhouetteCorrectionPlan(
        safe=True,
        defect_class=dcls,
        primary_view=pview,
        corroborating_views=corrob_views,
        mode=plan_mode,
        mask_spec=mask_spec,
        control_points=ctrl_pts,
        direction_blender=[round(float(x), 5) for x in comb_dir],
        displacement_scale_norm=out_disp_norm,
        target_bounds_blender=mask_spec.target_bounds_blender,
        notes=notes,
    )
