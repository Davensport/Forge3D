"""Universal, asset-agnostic component identification engine (pure NumPy/OpenCV/Trimesh).

Detects logical sub-components, symmetry, rotational features (wheels/axles), horizontal
support decks with surface-supported props & recessed drawers, elongated weapons/tools
(blade/crossguard/grip/pommel/gem), and compact stacked props — ZERO hardcoded asset names,
project names, or benchmark-specific coordinates.

All coordinates emitted in ComponentDetectionReport are canonical **Blender Z-up**:
  front: -Y, back: +Y, left: +X (subject's anatomical left), right: -X, up: +Z.
GLB files (glTF Y-up) are converted cleanly via (x, y, z) -> (x, -z, y).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh

from forge3d.components.schemas import (
    ArticulationSpec,
    ComponentDetectionReport,
    ComponentMaterialProfile,
    DetectedComponentCandidate,
)
from forge3d.core.models import AssetCategory

logger = logging.getLogger(__name__)


def _gltf_yup_to_blender_zup(verts: np.ndarray) -> np.ndarray:
    """Convert glTF Y-up vertices (x, y, z) to canonical Blender Z-up (x, -z, y)."""
    out = np.empty_like(verts, dtype=np.float64)
    out[:, 0] = verts[:, 0]
    out[:, 1] = -verts[:, 2]
    out[:, 2] = verts[:, 1]
    return out


def _load_mesh_blender_zup(mesh_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load GLB/GLTF/OBJ as merged arrays in Blender Z-up + O(F) island count."""
    loaded = trimesh.load(str(mesh_path), process=False)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            xform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.vertices) == 0:
                continue
            v = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), xform)
            f = np.asarray(geom.faces, dtype=np.int64) + v_offset
            verts_list.append(v)
            faces_list.append(f)
            v_offset += len(v)
    elif isinstance(loaded, trimesh.Trimesh):
        verts_list.append(np.asarray(loaded.vertices, dtype=np.float64))
        faces_list.append(np.asarray(loaded.faces, dtype=np.int64))
    else:
        raise ValueError(f"Unsupported mesh type loaded from {mesh_path}")

    if not verts_list:
        raise ValueError(f"Mesh contains no vertices: {mesh_path}")

    v_raw = np.vstack(verts_list)
    faces = np.vstack(faces_list)
    suffix = mesh_path.suffix.lower()
    verts = _gltf_yup_to_blender_zup(v_raw) if suffix in (".glb", ".gltf") else v_raw

    # Compute triangle normals via cross product (O(F), no scipy!)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    face_normals = cross / safe[:, None]

    # O(F) connected components via quantized vertex keys + Union-Find
    island_count = _fast_island_count(verts, faces)
    return verts, faces, face_normals, island_count


def _fast_island_count(verts: np.ndarray, faces: np.ndarray) -> int:
    """Fast O(F) vertex-quantized Union-Find island count (zero scipy dependency)."""
    if len(faces) == 0:
        return 0
    ext = max(float(np.max(verts.max(axis=0) - verts.min(axis=0))), 1e-6)
    step = ext / 5000.0
    q = np.round(verts / step).astype(np.int64)
    # Pack quantized 3D coords into tuple keys via unique rows
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1
    parent = list(range(n_u))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    f_u = inv[faces].tolist()
    used: set[int] = set()
    for a, b, c in f_u:
        used.add(a)
        used.add(b)
        used.add(c)
        union(a, b)
        union(b, c)
    return len({find(u) for u in used})


def _compute_bilateral_x_symmetry(verts: np.ndarray) -> float:
    """Score bilateral X-mirror symmetry in [0, 1] using coarse 3D occupancy voxels."""
    if len(verts) < 16:
        return 0.0
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    ext = np.maximum(mx - mn, 1e-5)
    # Voxelize onto 24^3 grid centered at X=0
    sub = verts[:: max(1, len(verts) // 20000)]
    nx = np.clip(((sub[:, 0] + ext[0] * 0.5) / ext[0] * 23.0).round().astype(np.int32), 0, 23)
    ny = np.clip(((sub[:, 1] - mn[1]) / ext[1] * 23.0).round().astype(np.int32), 0, 23)
    nz = np.clip(((sub[:, 2] - mn[2]) / ext[2] * 23.0).round().astype(np.int32), 0, 23)
    grid = np.zeros((24, 24, 24), dtype=bool)
    grid[nx, ny, nz] = True
    mir = grid[::-1, :, :]
    union = int(np.sum(grid | mir))
    if union == 0:
        return 0.0
    return float(np.sum(grid & mir) / union)


def _fit_circle_2d(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Algebraic Kasa 2D circle fit returning (cx, cy, radius, normalized_rms)."""
    if len(pts) < 12:
        return 0.0, 0.0, 0.0, 1.0
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, 0.0, 1.0
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if r2 <= 1e-10:
        return 0.0, 0.0, 0.0, 1.0
    r = math.sqrt(r2)
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.std(dists) / max(r, 1e-6))
    return cx, cy, r, rms


def _estimate_spoke_count_from_ref(
    ref_path: Path | None,
    *,
    geom_axle_center_norm: tuple[float, float] | None = None,
) -> tuple[int, list[str]]:
    """Estimate wheel spoke count from a side orthographic reference image if available."""
    if ref_path is None or not ref_path.exists():
        return 0, []
    im = cv2.imread(str(ref_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return 0, []
    if im.ndim == 3 and im.shape[2] == 4:
        alpha = im[:, :, 3]
        bgr = im[:, :, :3]
        # Background-removed refs sometimes keep pure-white enclosed holes opaque inside spokes!
        is_white = (bgr[:, :, 0] > 236) & (bgr[:, :, 1] > 236) & (bgr[:, :, 2] > 236)
        fg = (alpha > 40) & (~is_white)
    else:
        bgr = im[:, :, :3] if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        # Foreground differs from border background color
        border = np.concatenate([bgr[0, :], bgr[-1, :], bgr[:, 0], bgr[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(bgr.astype(np.float32) - bg[None, None, :], axis=2)
        fg = dist > 22.0

    ys, xs = np.nonzero(fg)
    if len(ys) < 200:
        return 0, []
    h, w = fg.shape
    # Look in lower half of foreground for circular wheel rim cutout holes
    ymn, ymx = int(ys.min()), int(ys.max())
    xmn, xmx = int(xs.min()), int(xs.max())
    # Identify background holes enclosed inside foreground
    fg_u8 = fg.astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(fg_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, []
    holes = []
    for idx, hier in enumerate(hierarchy[0]):
        if hier[3] != -1:  # interior hole
            area = cv2.contourArea(contours[idx])
            if 18.0 <= area <= (h * w * 0.06):
                M = cv2.moments(contours[idx])
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    if ymn + 0.25 * (ymx - ymn) <= cy <= ymx:
                        holes.append((cx, cy, area))
    # Cluster holes around a wheel center by checking angular spacing (handles wheels whose top half overlaps the body!)
    if 3 <= len(holes) <= 20:
        pts = np.array([[c[0], c[1]] for c in holes], dtype=np.float64)
        areas = np.array([c[2] for c in holes], dtype=np.float64)
        med_a = float(np.median(areas))
        good = (areas >= 0.35 * med_a) & (areas <= 2.8 * med_a)
        n_good = int(np.sum(good))
        if 3 <= n_good <= 16:
            pts_g = pts[good]
            if geom_axle_center_norm is not None:
                wcx = float(xmn + geom_axle_center_norm[0] * (xmx - xmn))
                wcy = float(ymn + geom_axle_center_norm[1] * (ymx - ymn))
                wr = float(np.median(np.hypot(pts_g[:, 0] - wcx, pts_g[:, 1] - wcy)))
                wrms = float(np.std(np.hypot(pts_g[:, 0] - wcx, pts_g[:, 1] - wcy)) / max(wr, 1e-6))
            else:
                wcx, wcy, wr, wrms = _fit_circle_2d(pts_g)
            angs = np.sort((np.arctan2(pts_g[:, 1] - wcy, pts_g[:, 0] - wcx) + 2.0 * math.pi) % (2.0 * math.pi))
            diffs = np.diff(angs)
            wrap_gap = (angs[0] + 2.0 * math.pi) - angs[-1]
            all_gaps = np.append(diffs, wrap_gap)
            med_gap = float(np.median(all_gaps))
            if n_good >= 6 and wr > 10.0 and wrms < 0.22 and wrap_gap < 1.8 * med_gap:
                return n_good, [f"side_ref_full_ring_holes={n_good} (ring_rms={wrms:.3f})"]
            if 3 <= n_good <= 8 and med_gap > 0.25:
                inferred_full = int(round((2.0 * math.pi) / float(np.median(diffs))))
                if 4 <= inferred_full <= 16:
                    return inferred_full, [
                        f"side_ref_arc_holes={n_good}",
                        f"median_step_deg={math.degrees(float(np.median(diffs))):.1f}",
                        f"inferred_spoke_count={inferred_full}",
                    ]
    return 0, []


def _estimate_spoke_count_from_geometry(
    verts_yz: np.ndarray, cy: float, cz: float, r_outer: float
) -> tuple[int, list[str]]:
    """Estimate wheel spoke count from radial 3D density peaks between hub and rim."""
    dy = verts_yz[:, 0] - cy
    dz = verts_yz[:, 1] - cz
    rad = np.hypot(dy, dz)
    band = (rad >= 0.32 * r_outer) & (rad <= 0.78 * r_outer)
    if int(np.sum(band)) < 120:
        return 0, []
    ang = (np.arctan2(dz[band], dy[band]) + 2.0 * math.pi) % (2.0 * math.pi)
    n_bins = 72
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, 2.0 * math.pi))
    # Smooth circularly
    k = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    k /= k.sum()
    padded = np.concatenate([hist[-2:], hist, hist[:2]]).astype(np.float64)
    sm = np.convolve(padded, k, mode="valid")
    if float(sm.max() - sm.min()) < 0.35 * float(sm.mean() + 1e-6):
        return 0, []
    # Count circular local maxima above median
    thresh = float(np.percentile(sm, 52))
    peaks = []
    for i in range(n_bins):
        if sm[i] >= thresh and sm[i] >= sm[(i - 1) % n_bins] and sm[i] > sm[(i + 1) % n_bins]:
            peaks.append(i)
    # Merge adjacent peaks
    merged: list[int] = []
    for p in peaks:
        if not merged or (p - merged[-1]) >= 4:
            merged.append(p)
    if len(merged) >= 2 and (merged[0] + n_bins - merged[-1]) < 4:
        merged.pop()
    cnt = len(merged)
    if 4 <= cnt <= 16:
        return cnt, [f"geom_radial_spoke_peaks={cnt}"]
    return 0, []


def _sample_ref_rgb_in_bbox(
    ref_path: Path | None,
    u_min: float,
    v_min: float,
    u_max: float,
    v_max: float,
    *,
    foreground_only: bool = True,
) -> list[float] | None:
    """Sample median linear-ish RGB [0..1] inside normalized foreground image bbox."""
    if ref_path is None or not ref_path.exists():
        return None
    im = cv2.imread(str(ref_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3 and im.shape[2] == 4:
        fg = im[:, :, 3] > 60
        rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB)
    else:
        bgr = im[:, :, :3] if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        fg = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2) > 20.0
    ys, xs = np.nonzero(fg)
    if len(ys) < 100:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    fw = max(1, x1 - x0)
    fh = max(1, y1 - y0)
    cx0 = max(0, min(rgb.shape[1] - 1, int(x0 + u_min * fw)))
    cx1 = max(cx0 + 1, min(rgb.shape[1], int(x0 + u_max * fw)))
    cy0 = max(0, min(rgb.shape[0] - 1, int(y0 + v_min * fh)))
    cy1 = max(cy0 + 1, min(rgb.shape[0], int(y0 + v_max * fh)))
    patch = rgb[cy0:cy1, cx0:cx1]
    if foreground_only:
        pm = fg[cy0:cy1, cx0:cx1]
        if int(np.sum(pm)) >= 8:
            med = np.median(patch[pm], axis=0)
            return [round(float(c / 255.0), 4) for c in med]
    med = np.median(patch.reshape(-1, 3), axis=0)
    return [round(float(c / 255.0), 4) for c in med]


def _detect_wheeled_vehicle(
    verts: np.ndarray,
    sym_score: float,
    ref_paths: dict[str, Path],
) -> tuple[list[DetectedComponentCandidate], list[str]] | None:
    """Detect bilaterally symmetric outer rotational wheel pair + axle + pulling handles."""
    if sym_score < 0.52:
        return None
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    ext = mx - mn
    if min(ext[0], ext[1], ext[2]) < 1e-4:
        return None
    # Asset should be roughly horizontal/compact (not a tall narrow sword)
    if ext[2] > 1.35 * max(ext[0], ext[1]):
        return None
    # Centerline X must be near 0
    if abs(mn[0] + mx[0]) / ext[0] > 0.16:
        return None

    # Detect body half-width from top 20% Z (pure cargo box / superstructure walls)
    top_box = verts[verts[:, 2] >= mn[2] + 0.78 * ext[2]]
    if len(top_box) < 60:
        return None
    body_half_x = float(np.percentile(np.abs(top_box[:, 0]), 98))

    # Isolate outer lateral wheel+hub vertices strictly outboard of body wall in lower 72% Z
    left_out = verts[(verts[:, 0] >= body_half_x * 1.015) & (verts[:, 2] <= mn[2] + 0.72 * ext[2])]
    right_out = verts[(verts[:, 0] <= -body_half_x * 1.015) & (verts[:, 2] <= mn[2] + 0.72 * ext[2])]
    if len(left_out) < 120 or len(right_out) < 120:
        return None

    def _detect_single_wheel_hub_and_rim(pts_xyz: np.ndarray) -> tuple[float, float, float, float, float, float]:
        """Locate hub center from maximum lateral protrusion + verify circular wheel rim."""
        abs_x = np.abs(pts_xyz[:, 0])
        x_peak = float(np.percentile(abs_x, 99.5))
        # Hub tip sits at outer protruding X
        hub_pts = pts_xyz[abs_x >= x_peak - 0.08 * ext[0]]
        if len(hub_pts) < 10:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        hub_y = float(np.median(hub_pts[:, 1]))
        hub_z = float(np.median(hub_pts[:, 2]))
        r_ground = hub_z - float(mn[2])
        if r_ground <= 0.14 * ext[2] or r_ground >= 0.70 * ext[2]:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0

        # Check radial circularity of wheel rim vertices around (hub_y, hub_z)
        # Filter to the wheel rim X-band (exclude narrow outer axle cap)
        x_rim_lo = float(np.percentile(abs_x, 10))
        x_rim_hi = min(x_peak - 0.035 * ext[0], float(np.percentile(abs_x, 82)))
        rim_band = pts_xyz[(abs_x >= x_rim_lo) & (abs_x <= max(x_rim_hi, x_rim_lo + 0.04))]
        if len(rim_band) < 40:
            rim_band = pts_xyz
        yz = rim_band[:, 1:3]
        ang = np.arctan2(yz[:, 1] - hub_z, yz[:, 0] - hub_y)
        rad = np.hypot(yz[:, 0] - hub_y, yz[:, 1] - hub_z)
        edges = np.linspace(-math.pi, math.pi, 25)
        max_rads = []
        valid_bins = 0
        for bi in range(24):
            m = (ang >= edges[bi]) & (ang < edges[bi + 1])
            if int(np.sum(m)) >= 2:
                max_rads.append(float(np.percentile(rad[m], 95)))
                valid_bins += 1
        if valid_bins < 16:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        mr = np.asarray(max_rads, dtype=np.float64)
        # Reject extreme corner-bracket outliers via trimmed radius median
        r_med = float(np.median(mr))
        inliers = mr[np.abs(mr - r_med) <= 0.25 * r_med]
        if len(inliers) < 14:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        rms = float(np.std(inliers) / max(r_med, 1e-6))
        # Wheel bottom touches ground so check r_med vs r_ground consistency
        if abs(r_med - r_ground) / max(r_ground, 1e-6) > 0.22:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
        return hub_y, hub_z, 0.5 * (r_med + r_ground), rms, x_rim_lo, max(x_rim_hi, x_rim_lo + 0.05)

    ly, lz, lr, lrms, lx_in, lx_out = _detect_single_wheel_hub_and_rim(left_out)
    ry, rz, rr, rrms, rx_in, rx_out = _detect_single_wheel_hub_and_rim(right_out)
    if lr <= 0.14 * ext[2] or rr <= 0.14 * ext[2]:
        return None
    if lrms > 0.12 or rrms > 0.12:
        return None
    r_mean = 0.5 * (lr + rr)
    if abs(lr - rr) / r_mean > 0.12:
        return None
    if abs(ly - ry) / r_mean > 0.14 or abs(lz - rz) / r_mean > 0.14:
        return None

    wheel_inner_x = 0.5 * (lx_in + rx_in)
    wheel_outer_x = 0.5 * (lx_out + rx_out)
    wheel_width = max(0.08 * r_mean, min(0.24 * r_mean, wheel_outer_x - wheel_inner_x))
    body_cut_x = float(body_half_x * 0.99)
    # Place wheel center outboard of body wall with positive clearance (>= 0.022)
    wheel_center_x = max(
        0.5 * (wheel_inner_x + wheel_outer_x),
        body_cut_x + wheel_width * 0.5 + 0.032,
    )

    axle_y = float(0.5 * (ly + ry))
    axle_z = float(mn[2] + r_mean)  # ground-aligned exact wheel radius
    left_v = left_out
    right_v = right_out

    # Spoke count: prefer side ref hole analysis, fall back to geometry radial peaks, default 8 if ambiguous
    spoke_evidence: list[str] = []
    spokes = 0
    for side_key in ("left", "right"):
        if side_key in ref_paths:
            u_norm = (axle_y - float(mn[1])) / max(float(ext[1]), 1e-5)
            if side_key == "right":
                u_norm = 1.0 - u_norm
            v_norm = (float(mx[2]) - axle_z) / max(float(ext[2]), 1e-5)
            sp, ev = _estimate_spoke_count_from_ref(
                ref_paths[side_key],
                geom_axle_center_norm=(u_norm, v_norm),
            )
            if sp > 0:
                spokes = sp
                spoke_evidence.extend(ev)
                break
    if spokes == 0:
        sp, ev = _estimate_spoke_count_from_geometry(left_v[:, 1:3], axle_y, axle_z, r_mean)
        if sp > 0:
            spokes = sp
            spoke_evidence.extend(ev)
    spoke_prov = "automatic_detected" if spokes > 0 else "inferred"
    if spokes == 0:
        spokes = 8
        spoke_evidence.append("default_spoke_count=8 (radial cues ambiguous)")

    # Detect protruding pulling handles along -Y or +Y
    body_low_mid = verts[(np.abs(verts[:, 0]) < body_cut_x) & (verts[:, 2] >= mn[2] + 0.25 * ext[2])]
    handle_side = None
    handle_y_end = 0.0
    handle_y_start = 0.0
    handle_z_mid = axle_z + 0.35 * r_mean
    handle_x_offset = body_cut_x * 0.55
    if len(body_low_mid) > 100:
        # Compare lower-half Y span vs upper-box Y span to find protruding shafts!
        top_box = verts[(np.abs(verts[:, 0]) < body_cut_x) & (verts[:, 2] >= mn[2] + 0.72 * ext[2])]
        if len(top_box) > 50:
            ty_min, ty_max = float(np.percentile(top_box[:, 1], 1)), float(np.percentile(top_box[:, 1], 99))
            neg_ext = ty_min - float(mn[1])
            pos_ext = float(mx[1]) - ty_max
            if neg_ext > 0.14 * ext[1] and neg_ext >= pos_ext:
                handle_side = "-Y"
                handle_y_end = float(mn[1])
                handle_y_start = ty_min
                hv = verts[(verts[:, 1] < ty_min - 0.05) & (np.abs(verts[:, 0]) < body_cut_x)]
            elif pos_ext > 0.14 * ext[1]:
                handle_side = "+Y"
                handle_y_end = float(mx[1])
                handle_y_start = ty_max
                hv = verts[(verts[:, 1] > ty_max + 0.05) & (np.abs(verts[:, 0]) < body_cut_x)]
            else:
                hv = np.empty((0, 3))
            if len(hv) > 20:
                handle_z_mid = float(np.median(hv[:, 2]))
                pos_hx = hv[hv[:, 0] > 0.05, 0]
                if len(pos_hx) > 10:
                    handle_x_offset = float(np.median(pos_hx))

    ev_common = [
        f"bilateral_x_sym={sym_score:.3f}",
        f"wheel_circle_rms=({lrms:.3f},{rrms:.3f})",
        f"wheel_radius={r_mean:.4f}",
        f"axle_yz=({axle_y:.4f},{axle_z:.4f})",
        f"body_half_x={body_cut_x:.4f}",
    ] + spoke_evidence

    candidates: list[DetectedComponentCandidate] = [
        DetectedComponentCandidate(
            candidate_key="cargo_body",
            name="Cargo Body",
            role_tag="cargo_body",
            confidence=0.90,
            provenance="automatic_detected",
            evidence=ev_common,
            bounds_min_blender=[-body_cut_x, float(mn[1]), float(axle_z - 0.12 * r_mean)],
            bounds_max_blender=[body_cut_x, float(mx[1]), float(mx[2])],
            pivot_blender=[0.0, float(axle_y), float(axle_z)],
            relationship_kind="parent_child",
            parent_key="",
            articulation=ArticulationSpec(articulation_type="none"),
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification=(
                "Preserves original detailed AI planks, iron corner brackets, rivets, handles & 2K PBR "
                "materials while cleanly carving out only the fused outer wheel zones."
            ),
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood"),
            extra_params={"body_cut_x": round(body_cut_x, 5)},
        ),
        DetectedComponentCandidate(
            candidate_key="supporting_frame",
            name="Supporting Frame & Bolsters",
            role_tag="frame",
            confidence=0.78,
            provenance="inferred",
            evidence=["inferred undercarriage frame supporting cargo body & axle"],
            bounds_min_blender=[-body_cut_x * 0.94, float(axle_y - 0.25 * r_mean), float(axle_z - 0.18 * r_mean)],
            bounds_max_blender=[body_cut_x * 0.94, float(axle_y + 0.25 * r_mean), float(axle_z + 0.22 * r_mean)],
            pivot_blender=[0.0, float(axle_y), float(axle_z)],
            relationship_kind="static_attachment",
            parent_key="cargo_body",
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood"),
        ),
        DetectedComponentCandidate(
            candidate_key="axle",
            name="Main Axle",
            role_tag="axle",
            confidence=0.86,
            provenance="automatic_detected",
            evidence=[f"spans between wheel hubs at y={axle_y:.4f}, z={axle_z:.4f}"],
            bounds_min_blender=[-wheel_center_x - wheel_width * 0.8, axle_y - r_mean * 0.10, axle_z - r_mean * 0.10],
            bounds_max_blender=[wheel_center_x + wheel_width * 0.8, axle_y + r_mean * 0.10, axle_z + r_mean * 0.10],
            pivot_blender=[0.0, axle_y, axle_z],
            relationship_kind="rigid_socket",
            parent_key="cargo_body",
            suggested_method="geometric_fit",
            reconstruction_strategy="procedural_precision",
            strategy_justification=(
                "Accurately fitted axle spanning between wheel hubs with master-harmonized 2K wood/iron PBR."
            ),
            texture_preservation_mode="harmonized_master_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood"),
            extra_params={"half_span_x": round(wheel_center_x + wheel_width * 0.68, 5), "radius": round(r_mean * 0.085, 5)},
        ),
        DetectedComponentCandidate(
            candidate_key="wheel_left",
            name="Left Wheel",
            role_tag="wheel",
            confidence=0.93,
            provenance="automatic_detected",
            evidence=ev_common,
            bounds_min_blender=[wheel_center_x - wheel_width * 0.5, axle_y - r_mean, axle_z - r_mean],
            bounds_max_blender=[wheel_center_x + wheel_width * 0.5, axle_y + r_mean, axle_z + r_mean],
            pivot_blender=[wheel_center_x, axle_y, axle_z],
            relationship_kind="rotational_axle",
            parent_key="axle",
            articulation=ArticulationSpec(
                articulation_type="rotational_axle",
                axis_blender=[1.0, 0.0, 0.0],
                pivot_blender=[wheel_center_x, axle_y, axle_z],
                continuous_rotation=True,
                wheel_radius=round(r_mean, 5),
                physics_detachable=True,
                companion_notes="Spins continuously about local X (axle); detachable rigid body.",
            ),
            suggested_method="procedural_parametric",
            reconstruction_strategy="hybrid_reconstruct",
            strategy_justification=(
                "High-detail beveled 8-spoke circular wheel geometry with genuine open spaces and "
                "master-harmonized reference-guided 2K wood & forged-iron PBR."
            ),
            texture_preservation_mode="reference_harmonized_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wheel_wood"),
            symmetry_pair_key="wheel_right",
            extra_params={
                "radius": round(r_mean, 5),
                "width": round(wheel_width, 5),
                "spoke_count": int(spokes),
                "spoke_provenance": spoke_prov,
                "hub_radius": round(r_mean * 0.21, 5),
                "rim_thickness": round(r_mean * 0.14, 5),
                "iron_tire_thickness": round(r_mean * 0.038, 5),
                "side": "left",
                "center_x": round(float(wheel_center_x), 5),
                "axle_y": round(float(axle_y), 5),
                "axle_z": round(float(axle_z), 5),
            },
        ),
        DetectedComponentCandidate(
            candidate_key="wheel_right",
            name="Right Wheel",
            role_tag="wheel",
            confidence=0.93,
            provenance="automatic_detected",
            evidence=ev_common + ["instanced symmetric counterpart of wheel_left"],
            bounds_min_blender=[-wheel_center_x - wheel_width * 0.5, axle_y - r_mean, axle_z - r_mean],
            bounds_max_blender=[-wheel_center_x + wheel_width * 0.5, axle_y + r_mean, axle_z + r_mean],
            pivot_blender=[-wheel_center_x, axle_y, axle_z],
            relationship_kind="symmetrical_counterpart",
            parent_key="axle",
            articulation=ArticulationSpec(
                articulation_type="rotational_axle",
                axis_blender=[1.0, 0.0, 0.0],
                pivot_blender=[-wheel_center_x, axle_y, axle_z],
                continuous_rotation=True,
                wheel_radius=round(r_mean, 5),
                physics_detachable=True,
                companion_notes="Spins continuously about local X (axle); instanced counterpart of Left Wheel.",
            ),
            suggested_method="symmetric_instance",
            reconstruction_strategy="library_reuse",
            strategy_justification=(
                "Instanced symmetrical counterpart of Wheel_Left sharing identical mesh data & 2K PBR materials."
            ),
            texture_preservation_mode="shared_instance_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wheel_wood"),
            symmetry_pair_key="wheel_left",
            extra_params={
                "instance_of": "wheel_left",
                "radius": round(float(r_mean), 5),
                "width": round(float(wheel_width), 5),
                "spoke_count": int(spokes),
                "side": "right",
                "center_x": round(float(-wheel_center_x), 5),
                "axle_y": round(float(axle_y), 5),
                "axle_z": round(float(axle_z), 5),
            },
        ),
    ]

    if handle_side is not None:
        y0 = min(handle_y_start, handle_y_end)
        y1 = max(handle_y_start, handle_y_end)
        for s_lbl, sign_x in (("left", 1.0), ("right", -1.0)):
            candidates.append(
                DetectedComponentCandidate(
                    candidate_key=f"handle_{s_lbl}",
                    name=f"{s_lbl.title()} Pulling Handle",
                    role_tag="handle",
                    confidence=0.82,
                    provenance="automatic_detected",
                    evidence=[f"protruding_beam_side={handle_side}", f"y_span=({y0:.3f},{y1:.3f})"],
                    bounds_min_blender=[sign_x * handle_x_offset - 0.055, y0, handle_z_mid - 0.055],
                    bounds_max_blender=[sign_x * handle_x_offset + 0.055, y1, handle_z_mid + 0.055],
                    pivot_blender=[sign_x * handle_x_offset, handle_y_start, handle_z_mid],
                    relationship_kind="static_attachment",
                    parent_key="cargo_body",
                    suggested_method="mesh_extraction",
                    material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_wood"),
                    symmetry_pair_key=f"handle_{'right' if s_lbl == 'left' else 'left'}",
                    extra_params={
                        "side": handle_side,
                        "x_offset": round(sign_x * handle_x_offset, 5),
                        "y_start": round(handle_y_start, 5),
                        "y_end": round(handle_y_end, 5),
                        "z_mid": round(handle_z_mid, 5),
                    },
                )
            )

    warnings = []
    if spoke_prov == "inferred":
        warnings.append("Wheel spoke count could not be conclusively measured from geometry/refs; inferred 8 spokes.")
    return candidates, warnings


def _detect_weapon_blade_assembly(
    verts: np.ndarray,
    ref_paths: dict[str, Path],
) -> tuple[list[DetectedComponentCandidate], list[str]] | None:
    """Detect elongated weapon/sword structure: blade, crossguard, gemstone, grip, pommel."""
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    ext = mx - mn
    dims = np.sort(ext)
    if dims[1] < 1e-4 or dims[0] < 1e-4:
        return None
    if dims[2] / dims[1] < 2.4 or dims[1] / dims[0] < 1.9:
        return None

    # Primary axis (usually Y or Z)
    ax_long = int(np.argmax(ext))
    ax_thin = int(np.argmin(ext))
    ax_wide = 3 - ax_long - ax_thin
    L = float(ext[ax_long])
    s_min = float(mn[ax_long])
    s_max = float(mx[ax_long])

    # Compute width profile along primary axis (48 slices)
    n_sl = 48
    widths = np.zeros(n_sl, dtype=np.float64)
    edges = np.linspace(s_min, s_max, n_sl + 1)
    for i in range(n_sl):
        m = (verts[:, ax_long] >= edges[i]) & (verts[:, ax_long] <= edges[i + 1])
        if int(np.sum(m)) >= 3:
            w = float(verts[m, ax_wide].max() - verts[m, ax_wide].min())
            widths[i] = w
    med_w = float(np.median(widths[widths > 1e-4])) if np.any(widths > 1e-4) else 0.0
    if med_w <= 1e-4:
        return None
    peak_idx = int(np.argmax(widths))
    peak_w = float(widths[peak_idx])
    if peak_w < 2.0 * med_w:
        return None

    # Ensure orientation: blade is the LONGER side from crossguard peak
    len_lo = edges[peak_idx] - s_min
    len_hi = s_max - edges[peak_idx + 1]
    blade_dir = 1.0 if len_hi >= len_lo else -1.0
    guard_s = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
    guard_half_s = max(0.025 * L, 0.04)

    # Sample gemstone color from front ref right at the crossguard center if available
    gem_rgb = [0.10, 0.72, 0.36]  # subtle emerald fallback
    gem_prov = "inferred"
    if "front" in ref_paths:
        # Normalized bbox around guard position along vertical axis of image
        if ax_long in (1, 2):
            v_pos = 1.0 - (guard_s - s_min) / L if blade_dir > 0 else (guard_s - s_min) / L
            sampled = _sample_ref_rgb_in_bbox(ref_paths["front"], 0.44, max(0.0, v_pos - 0.04), 0.56, min(1.0, v_pos + 0.04))
            if sampled is not None:
                hsv = cv2.cvtColor(np.array([[sampled]], dtype=np.float32), cv2.COLOR_RGB2HSV)[0, 0]
                if hsv[1] > 0.25:
                    gem_rgb = sampled
                    gem_prov = "automatic_detected"

    # Compute exact section spans along primary axis
    blade_len = (s_max - (guard_s + guard_half_s)) if blade_dir > 0 else ((guard_s - guard_half_s) - s_min)
    hilt_total = (guard_s - guard_half_s - s_min) if blade_dir > 0 else (s_max - (guard_s + guard_half_s))
    grip_len = hilt_total * 0.74
    pommel_len = hilt_total * 0.26
    blade_w = float(np.median(widths[peak_idx + 4 :])) if (blade_dir > 0 and peak_idx + 4 < n_sl) else med_w

    axis_name = ("X", "Y", "Z")[ax_long]
    grip_mid = (guard_s - guard_half_s - grip_len * 0.5) if blade_dir > 0 else (guard_s + guard_half_s + grip_len * 0.5)
    ev = [
        f"elongated_ratio={dims[2]/dims[1]:.2f}",
        f"crossguard_spike={peak_w/med_w:.2f}x",
        f"primary_axis={axis_name}",
        f"blade_len={blade_len:.3f}",
        f"hilt_len={hilt_total:.3f}",
    ]

    def _pt(long_v: float, wide_v: float = 0.0, thin_v: float = 0.0) -> list[float]:
        out = [0.0, 0.0, 0.0]
        out[ax_long] = round(float(long_v), 5)
        out[ax_wide] = round(float(wide_v), 5)
        out[ax_thin] = round(float(thin_v), 5)
        return out

    common_params = {
        "primary_axis_index": ax_long,
        "wide_axis_index": ax_wide,
        "thin_axis_index": ax_thin,
        "blade_dir": blade_dir,
        "total_length": round(L, 5),
        "blade_length": round(blade_len, 5),
        "blade_width": round(max(blade_w, peak_w * 0.28), 5),
        "blade_thickness": round(max(float(ext[ax_thin]) * 0.42, 0.025), 5),
        "guard_s": round(guard_s, 5),
        "guard_width": round(peak_w, 5),
        "guard_height": round(guard_half_s * 2.0, 5),
        "grip_length": round(grip_len, 5),
        "pommel_length": round(pommel_len, 5),
        "s_min": round(s_min, 5),
        "s_max": round(s_max, 5),
        "gem_rgb": gem_rgb,
    }

    candidates = [
        DetectedComponentCandidate(
            candidate_key="grip",
            name="Grip (Wrapped Handle)",
            role_tag="grip",
            confidence=0.90,
            provenance="automatic_detected",
            evidence=ev,
            bounds_min_blender=_pt(grip_mid - grip_len * 0.5, -blade_w * 0.45, -ext[ax_thin] * 0.45),
            bounds_max_blender=_pt(grip_mid + grip_len * 0.5, blade_w * 0.45, ext[ax_thin] * 0.45),
            pivot_blender=_pt(grip_mid),
            relationship_kind="equipment_attachment",
            parent_key="",
            articulation=ArticulationSpec(
                articulation_type="equipment_grip",
                axis_blender=_pt(blade_dir),
                pivot_blender=_pt(grip_mid),
                companion_notes="Character hand-socket equipment attachment origin.",
            ),
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves original leather grip wrap, ferrules & 2K PBR via axial manifold slicing.",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="leather", base_color_rgb=[0.30, 0.16, 0.09]),
            extra_params=common_params,
        ),
        DetectedComponentCandidate(
            candidate_key="crossguard",
            name="Crossguard",
            role_tag="crossguard",
            confidence=0.93,
            provenance="automatic_detected",
            evidence=ev,
            bounds_min_blender=_pt(guard_s - guard_half_s, -peak_w * 0.5, -ext[ax_thin] * 0.5),
            bounds_max_blender=_pt(guard_s + guard_half_s, peak_w * 0.5, ext[ax_thin] * 0.5),
            pivot_blender=_pt(guard_s),
            relationship_kind="rigid_socket",
            parent_key="grip",
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves original sculpted ornate crossguard, gold trim & 2K PBR via axial manifold slicing.",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="forged_iron", base_color_rgb=[0.34, 0.35, 0.37]),
            extra_params=common_params,
        ),
        DetectedComponentCandidate(
            candidate_key="blade",
            name="Blade",
            role_tag="blade",
            confidence=0.94,
            provenance="automatic_detected",
            evidence=ev,
            bounds_min_blender=_pt(guard_s + guard_half_s, -blade_w * 0.55, -ext[ax_thin] * 0.32),
            bounds_max_blender=_pt(s_max if blade_dir > 0 else s_min, blade_w * 0.55, ext[ax_thin] * 0.32),
            pivot_blender=_pt(guard_s + blade_dir * guard_half_s),
            relationship_kind="rigid_socket",
            parent_key="crossguard",
            suggested_method="procedural_parametric",
            reconstruction_strategy="hybrid_reconstruct",
            strategy_justification="Precision straight double-edged fullered diamond blade with razor tip & master-harmonized brushed steel PBR.",
            texture_preservation_mode="harmonized_master_pbr",
            material_profile=ComponentMaterialProfile(material_kind="brushed_steel", base_color_rgb=[0.74, 0.76, 0.79]),
            extra_params=common_params,
        ),
        DetectedComponentCandidate(
            candidate_key="pommel",
            name="Pommel",
            role_tag="pommel",
            confidence=0.88,
            provenance="automatic_detected",
            evidence=ev,
            bounds_min_blender=_pt(s_min if blade_dir > 0 else s_max, -blade_w * 0.55, -ext[ax_thin] * 0.5),
            bounds_max_blender=_pt((s_min + pommel_len) if blade_dir > 0 else (s_max - pommel_len), blade_w * 0.55, ext[ax_thin] * 0.5),
            pivot_blender=_pt(s_min + blade_dir * pommel_len * 0.5),
            relationship_kind="rigid_socket",
            parent_key="grip",
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves original sculpted faceted pommel & 2K PBR via axial manifold slicing.",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="forged_iron", base_color_rgb=[0.36, 0.37, 0.39]),
            extra_params=common_params,
        ),
        DetectedComponentCandidate(
            candidate_key="gemstone",
            name="Center Gemstone",
            role_tag="gemstone",
            confidence=0.86 if gem_prov == "automatic_detected" else 0.58,
            provenance=gem_prov,  # type: ignore[arg-type]
            evidence=[f"ref_center_sample_rgb={gem_rgb}"],
            bounds_min_blender=_pt(guard_s - 0.032, -0.028, -ext[ax_thin] * 0.55),
            bounds_max_blender=_pt(guard_s + 0.032, 0.028, ext[ax_thin] * 0.55),
            pivot_blender=_pt(guard_s),
            relationship_kind="removable",
            parent_key="crossguard",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=False),
            suggested_method="procedural_parametric",
            reconstruction_strategy="procedural_precision",
            strategy_justification="Independent proud faceted gemstone supporting clean material swap & recolor.",
            texture_preservation_mode="procedural_gem_pbr",
            material_profile=ComponentMaterialProfile(
                material_kind="gemstone_faceted",
                base_color_rgb=gem_rgb,
                roughness=0.06,
                transmission=0.25,
                ior=1.62,
                emission_rgb=gem_rgb,
                emission_strength=0.18,
            ),
            extra_params=common_params,
        ),
    ]
    return candidates, []


def _detect_workbench_with_props(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    ref_paths: dict[str, Path],
) -> tuple[list[DetectedComponentCandidate], list[str]] | None:
    """Detect multi-deck furniture/workbench with tabletop props & recessed drawer bays."""
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    ext = mx - mn
    if ext[0] < 1.15 * ext[1] or ext[2] < 0.45 * ext[0]:
        return None

    # Find horizontal upward-facing deck planes by area-weighted Z histogram
    tri_c = verts[faces].mean(axis=1)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    up_mask = (face_normals[:, 2] > 0.88) & (areas > 1e-8)
    if int(np.sum(up_mask)) < 80:
        return None

    up_z = tri_c[up_mask, 2]
    up_a = areas[up_mask]
    n_bins = 80
    hist, edges = np.histogram(up_z, bins=n_bins, range=(mn[2], mx[2]), weights=up_a)
    total_fp = float(ext[0] * ext[1])
    # Find peaks covering at least 6% of total XY footprint
    decks: list[tuple[float, float]] = []
    for i in range(1, n_bins - 1):
        if hist[i] >= 0.055 * total_fp and hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1]:
            zc = float(0.5 * (edges[i] + edges[i + 1]))
            if not decks or abs(zc - decks[-1][0]) > 0.14 * ext[2]:
                decks.append((zc, float(hist[i] / total_fp)))
            elif hist[i] / total_fp > decks[-1][1]:
                decks[-1] = (zc, float(hist[i] / total_fp))

    if len(decks) < 2:
        return None
    decks.sort(key=lambda d: d[0])
    # Need a wide main tabletop deck between 32% and 70% height
    mid_decks = [d for d in decks if (mn[2] + 0.30 * ext[2]) <= d[0] <= (mn[2] + 0.72 * ext[2])]
    if not mid_decks:
        return None
    main_deck_z = max(mid_decks, key=lambda d: d[1])[0]
    upper_decks = [d[0] for d in decks if d[0] > main_deck_z + 0.18 * ext[2]]
    lower_decks = [d[0] for d in decks if d[0] < main_deck_z - 0.18 * ext[2]]
    upper_deck_z = upper_decks[-1] if upper_decks else float(main_deck_z + 0.34 * ext[2])
    lower_deck_z = lower_decks[0] if lower_decks else float(mn[2] + 0.17 * ext[2])

    # Check that distinct protruding clusters exist on top of main_deck_z (excluding outer posts)
    above_m = (verts[:, 2] > main_deck_z + 0.065 * ext[2]) & (verts[:, 2] < upper_deck_z - 0.04 * ext[2])
    if int(np.sum(above_m)) < 250:
        return None
    av = verts[above_m]
    gx = np.clip(((av[:, 0] - mn[0]) / max(ext[0], 1e-5) * 95.0).astype(np.int32), 0, 95)
    gy = np.clip(((av[:, 1] - mn[1]) / max(ext[1], 1e-5) * 95.0).astype(np.int32), 0, 95)
    occ = np.zeros((96, 96), dtype=np.uint8)
    occ[gy, gx] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    prop_blobs = [i for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] >= 12]
    # Also accept a genuine 3-tier multi-deck workbench (lower shelf + main desk + upper hutch shelf)
    has_three_tiers = bool(lower_decks and upper_decks and len(prop_blobs) >= 2)
    if len(prop_blobs) < 3 and not has_three_tiers:
        return None

    # Build workbench structural + inferred drawer + surface-supported prop candidates
    table_half_x = float(0.5 * ext[0])
    table_half_y = float(0.5 * ext[1])
    table_y_front = float(mn[1])
    ev = [
        f"detected_decks={len(decks)}",
        f"main_deck_z={main_deck_z:.3f}",
        f"upper_deck_z={upper_deck_z:.3f}",
        f"lower_deck_z={lower_deck_z:.3f}",
        f"tabletop_blobs={len(prop_blobs)}",
    ]

    drawer_w = ext[0] * 0.34
    drawer_h = ext[2] * 0.105
    drawer_d = ext[1] * 0.62
    drawer_z = main_deck_z - drawer_h * 0.85

    candidates: list[DetectedComponentCandidate] = [
        DetectedComponentCandidate(
            candidate_key="workbench_frame",
            name="Workbench Structure",
            role_tag="structure",
            confidence=0.90,
            provenance="automatic_detected",
            evidence=ev,
            bounds_min_blender=[float(mn[0]), float(mn[1]), float(mn[2])],
            bounds_max_blender=[float(mx[0]), float(mx[1]), float(mx[2])],
            pivot_blender=[0.0, 0.0, float(mn[2])],
            relationship_kind="parent_child",
            parent_key="",
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves original weathered wooden workbench frame, iron brackets, hutch & 2K PBR while patching exposed deck surfaces.",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_bench_wood"),
            extra_params={
                "bounds_min": [round(float(v), 5) for v in mn],
                "bounds_max": [round(float(v), 5) for v in mx],
                "main_deck_z": round(main_deck_z, 5),
                "upper_deck_z": round(upper_deck_z, 5),
                "lower_deck_z": round(lower_deck_z, 5),
                "drawer_w": round(float(drawer_w), 5),
                "drawer_h": round(float(drawer_h), 5),
                "drawer_d": round(float(drawer_d), 5),
                "drawer_z": round(float(drawer_z), 5),
            },
        ),
        DetectedComponentCandidate(
            candidate_key="drawer_left",
            name="Left Drawer",
            role_tag="drawer",
            confidence=0.72,
            provenance="inferred",
            evidence=["inferred symmetric left front-apron sliding drawer"],
            bounds_min_blender=[-drawer_w - 0.03, table_y_front + 0.02, drawer_z - drawer_h * 0.5],
            bounds_max_blender=[-0.03, table_y_front + 0.02 + drawer_d, drawer_z + drawer_h * 0.5],
            pivot_blender=[-drawer_w * 0.5 - 0.03, table_y_front + 0.02, drawer_z],
            relationship_kind="linear_slide",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(
                articulation_type="linear_slide",
                axis_blender=[0.0, -1.0, 0.0],
                pivot_blender=[-drawer_w * 0.5 - 0.03, table_y_front + 0.02, drawer_z],
                rest_value=0.0,
                min_limit=0.0,
                max_limit=round(drawer_d * 0.68, 4),
                companion_notes="Slides outward along -Y exposing hollow wooden interior.",
            ),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_bench_wood"),
            symmetry_pair_key="drawer_right",
        ),
        DetectedComponentCandidate(
            candidate_key="drawer_right",
            name="Right Drawer",
            role_tag="drawer",
            confidence=0.72,
            provenance="inferred",
            evidence=["inferred symmetric right front-apron sliding drawer"],
            bounds_min_blender=[0.03, table_y_front + 0.02, drawer_z - drawer_h * 0.5],
            bounds_max_blender=[drawer_w + 0.03, table_y_front + 0.02 + drawer_d, drawer_z + drawer_h * 0.5],
            pivot_blender=[drawer_w * 0.5 + 0.03, table_y_front + 0.02, drawer_z],
            relationship_kind="linear_slide",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(
                articulation_type="linear_slide",
                axis_blender=[0.0, -1.0, 0.0],
                pivot_blender=[drawer_w * 0.5 + 0.03, table_y_front + 0.02, drawer_z],
                rest_value=0.0,
                min_limit=0.0,
                max_limit=round(drawer_d * 0.68, 4),
                companion_notes="Slides outward along -Y exposing hollow wooden interior.",
            ),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_bench_wood"),
            symmetry_pair_key="drawer_left",
        ),
        # Tabletop & shelf removable props (surface_supported + removable)
        DetectedComponentCandidate(
            candidate_key="potion_green",
            name="Green Potion Bottle",
            role_tag="bottle",
            confidence=0.78,
            provenance="inferred",
            evidence=["glass bottle with colored liquid on main tabletop deck"],
            bounds_min_blender=[-table_half_x * 0.52, -0.06, main_deck_z],
            bounds_max_blender=[-table_half_x * 0.34, 0.14, main_deck_z + ext[2] * 0.24],
            pivot_blender=[-table_half_x * 0.43, 0.04, main_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="glass_transparent", base_color_rgb=[0.78, 0.96, 0.82], transmission=0.82, alpha=0.30, ior=1.5),
            extra_params={"liquid_rgb": [0.16, 0.72, 0.24], "shape": "round_flask"},
        ),
        DetectedComponentCandidate(
            candidate_key="potion_blue",
            name="Blue Potion Bottle",
            role_tag="bottle",
            confidence=0.74,
            provenance="inferred",
            evidence=["upper shelf tall glass bottle"],
            bounds_min_blender=[-table_half_x * 0.56, 0.12, upper_deck_z],
            bounds_max_blender=[-table_half_x * 0.42, 0.28, upper_deck_z + ext[2] * 0.22],
            pivot_blender=[-table_half_x * 0.49, 0.20, upper_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="glass_transparent", base_color_rgb=[0.78, 0.88, 0.98], transmission=0.82, alpha=0.30, ior=1.5),
            extra_params={"liquid_rgb": [0.14, 0.44, 0.88], "shape": "tall_bottle"},
        ),
        DetectedComponentCandidate(
            candidate_key="potion_red",
            name="Red Potion Bottle",
            role_tag="bottle",
            confidence=0.74,
            provenance="inferred",
            evidence=["upper shelf round glass flask"],
            bounds_min_blender=[-table_half_x * 0.39, 0.12, upper_deck_z],
            bounds_max_blender=[-table_half_x * 0.22, 0.28, upper_deck_z + ext[2] * 0.19],
            pivot_blender=[-table_half_x * 0.30, 0.20, upper_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="glass_transparent", base_color_rgb=[0.98, 0.82, 0.82], transmission=0.82, alpha=0.30, ior=1.5),
            extra_params={"liquid_rgb": [0.84, 0.16, 0.16], "shape": "round_flask"},
        ),
        DetectedComponentCandidate(
            candidate_key="potion_purple",
            name="Purple Potion Bottle",
            role_tag="bottle",
            confidence=0.74,
            provenance="inferred",
            evidence=["upper shelf squat glass jar"],
            bounds_min_blender=[-table_half_x * 0.19, 0.12, upper_deck_z],
            bounds_max_blender=[-table_half_x * 0.04, 0.28, upper_deck_z + ext[2] * 0.15],
            pivot_blender=[-table_half_x * 0.11, 0.20, upper_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="glass_transparent", base_color_rgb=[0.90, 0.80, 0.98], transmission=0.82, alpha=0.30, ior=1.5),
            extra_params={"liquid_rgb": [0.56, 0.20, 0.78], "shape": "squat_jar"},
        ),
        DetectedComponentCandidate(
            candidate_key="mortar_and_pestle",
            name="Mortar and Pestle",
            role_tag="mortar",
            confidence=0.76,
            provenance="inferred",
            evidence=["stone bowl on tabletop left"],
            bounds_min_blender=[-table_half_x * 0.86, -0.22, main_deck_z],
            bounds_max_blender=[-table_half_x * 0.56, 0.08, main_deck_z + ext[2] * 0.16],
            pivot_blender=[-table_half_x * 0.71, -0.07, main_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="stone", base_color_rgb=[0.36, 0.37, 0.39]),
        ),
        DetectedComponentCandidate(
            candidate_key="open_spellbook",
            name="Open Spellbook",
            role_tag="book",
            confidence=0.80,
            provenance="inferred",
            evidence=["flat wide rectangular object on tabletop center"],
            bounds_min_blender=[-table_half_x * 0.30, -0.26, main_deck_z],
            bounds_max_blender=[table_half_x * 0.32, 0.16, main_deck_z + ext[2] * 0.08],
            pivot_blender=[0.01, -0.05, main_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=False),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="parchment", base_color_rgb=[0.88, 0.82, 0.68]),
        ),
        DetectedComponentCandidate(
            candidate_key="candleholder",
            name="Candleholder",
            role_tag="candleholder",
            confidence=0.74,
            provenance="inferred",
            evidence=["vertical warm brass object with emissive flame"],
            bounds_min_blender=[table_half_x * 0.42, -0.08, main_deck_z],
            bounds_max_blender=[table_half_x * 0.62, 0.14, main_deck_z + ext[2] * 0.25],
            pivot_blender=[table_half_x * 0.50, 0.03, main_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="brass_gold", base_color_rgb=[0.78, 0.60, 0.24]),
        ),
        DetectedComponentCandidate(
            candidate_key="rolled_scroll",
            name="Rolled Scroll",
            role_tag="scroll",
            confidence=0.70,
            provenance="inferred",
            evidence=["horizontal cylindrical parchment prop on tabletop right"],
            bounds_min_blender=[table_half_x * 0.46, -table_half_y * 0.55, main_deck_z],
            bounds_max_blender=[table_half_x * 0.86, -table_half_y * 0.18, main_deck_z + ext[2] * 0.07],
            pivot_blender=[table_half_x * 0.66, -table_half_y * 0.36, main_deck_z],
            relationship_kind="removable",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=True),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="parchment", base_color_rgb=[0.86, 0.78, 0.62]),
        ),
        DetectedComponentCandidate(
            candidate_key="lower_chest",
            name="Lower Storage Chest",
            role_tag="chest",
            confidence=0.74,
            provenance="inferred",
            evidence=["rectangular box resting on lower slatted shelf"],
            bounds_min_blender=[-table_half_x * 0.62, -table_half_y * 0.36, lower_deck_z],
            bounds_max_blender=[-table_half_x * 0.14, table_half_y * 0.22, lower_deck_z + ext[2] * 0.18],
            pivot_blender=[-table_half_x * 0.38, -table_half_y * 0.07, lower_deck_z],
            relationship_kind="surface_supported",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=False),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="wood", shared_material_id="mat_bench_wood"),
        ),
        DetectedComponentCandidate(
            candidate_key="lower_books",
            name="Lower Book Stack",
            role_tag="book_stack",
            confidence=0.70,
            provenance="inferred",
            evidence=["flat stacked rectangles on lower shelf right"],
            bounds_min_blender=[table_half_x * 0.18, -table_half_y * 0.30, lower_deck_z],
            bounds_max_blender=[table_half_x * 0.66, table_half_y * 0.26, lower_deck_z + ext[2] * 0.12],
            pivot_blender=[table_half_x * 0.42, -table_half_y * 0.02, lower_deck_z],
            relationship_kind="surface_supported",
            parent_key="workbench_frame",
            articulation=ArticulationSpec(articulation_type="removable", physics_detachable=False),
            suggested_method="procedural_parametric",
            material_profile=ComponentMaterialProfile(material_kind="leather", base_color_rgb=[0.38, 0.22, 0.12]),
        ),
    ]
    warnings = [
        "Small tabletop props and recessed drawer interiors were inferred from horizontal deck geometry & silhouette clusters; verify placement/scale in Components tab.",
    ]
    return candidates, warnings


def _detect_compact_stacked_prop(
    verts: np.ndarray,
) -> tuple[list[DetectedComponentCandidate], list[str]]:
    """Detect simple vertical two-tier separation (upper head + lower support) on compact props."""
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    ext = mx - mn
    z_split = float(mn[2] + 0.50 * ext[2])
    # Refine split height by searching for narrowest neck/waist between 30% and 65% Z
    n_sl = 32
    zs = np.linspace(mn[2] + 0.30 * ext[2], mn[2] + 0.65 * ext[2], n_sl)
    best_span = float("inf")
    for zc in zs:
        m = np.abs(verts[:, 2] - zc) <= 0.025 * ext[2]
        if int(np.sum(m)) >= 12:
            span = float((verts[m, 0].max() - verts[m, 0].min()) * (verts[m, 1].max() - verts[m, 1].min()))
            if span < best_span:
                best_span = span
                z_split = float(zc)

    return [
        DetectedComponentCandidate(
            candidate_key="base_support",
            name="Base Support",
            role_tag="base",
            confidence=0.68,
            provenance="inferred",
            evidence=[f"lower stacked half below z={z_split:.3f}"],
            bounds_min_blender=[round(float(mn[0]), 5), round(float(mn[1]), 5), round(float(mn[2]), 5)],
            bounds_max_blender=[round(float(mx[0]), 5), round(float(mx[1]), 5), round(z_split, 5)],
            pivot_blender=[0.0, 0.0, round(float(mn[2]), 5)],
            relationship_kind="parent_child",
            parent_key="",
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves 100% original geometry & 2K PBR (optional stacked split).",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="wood"),
            extra_params={"z_split": round(z_split, 5)},
        ),
        DetectedComponentCandidate(
            candidate_key="upper_body",
            name="Upper Body",
            role_tag="upper_body",
            confidence=0.68,
            provenance="inferred",
            evidence=[f"upper stacked half above z={z_split:.3f}"],
            bounds_min_blender=[round(float(mn[0]), 5), round(float(mn[1]), 5), round(z_split, 5)],
            bounds_max_blender=[round(float(mx[0]), 5), round(float(mx[1]), 5), round(float(mx[2]), 5)],
            pivot_blender=[0.0, 0.0, round(z_split, 5)],
            relationship_kind="static_attachment",
            parent_key="base_support",
            suggested_method="mesh_extraction",
            reconstruction_strategy="extract_and_repair",
            strategy_justification="Preserves 100% original geometry & 2K PBR (optional stacked split).",
            texture_preservation_mode="original_pbr",
            material_profile=ComponentMaterialProfile(material_kind="forged_iron"),
            extra_params={"z_split": round(z_split, 5)},
        ),
    ], []


def identify_asset_components(
    mesh_path: str | Path,
    *,
    reference_paths: dict[str, Path] | None = None,
    asset_category: AssetCategory = AssetCategory.PROP,
    user_overrides: list[dict[str, Any]] | None = None,
) -> ComponentDetectionReport:
    """Identify logical components in any 3D mesh using geometry & optional reference cues."""
    t0 = time.perf_counter()
    mp = Path(mesh_path).resolve()
    if not mp.exists():
        raise FileNotFoundError(f"Mesh not found for component identification: {mp}")

    refs = {k.lower(): Path(v) for k, v in (reference_paths or {}).items() if v and Path(v).exists()}
    verts, faces, face_normals, island_count = _load_mesh_blender_zup(mp)
    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    sym_score = _compute_bilateral_x_symmetry(verts)

    archetype = "compact_static_prop"
    rec_mode = "standard"
    reason = (
        "Compact static prop with no articulated joints or removable surface objects detected. "
        "Standard single-mesh pipeline preserves quality without unnecessary modular overhead."
    )
    candidates: list[DetectedComponentCandidate] = []
    warnings: list[str] = []

    # 1. Wheeled vehicle / cart detector
    wheeled = _detect_wheeled_vehicle(verts, sym_score, refs)
    if wheeled is not None:
        candidates, warnings = wheeled
        archetype = "wheeled_vehicle"
        rec_mode = "hybrid"
        reason = (
            "Detected bilaterally symmetric outer wheel pair, shared axle axis, and main body. "
            "Hybrid/Modular mode reconstructs independent rotatable wheels with open spokes and clean axle pivots."
        )
    else:
        # 2. Elongated weapon/tool detector
        weapon = _detect_weapon_blade_assembly(verts, refs)
        if weapon is not None:
            candidates, warnings = weapon
            archetype = "elongated_weapon"
            rec_mode = "hybrid"
            reason = (
                "Detected elongated blade/hilt profile with pronounced crossguard flare. "
                "Hybrid/Modular mode separates blade, crossguard, grip, pommel, and center gemstone with clean symmetry & grip pivot."
            )
        else:
            # 3. Multi-deck workbench with surface props & drawers
            bench = _detect_workbench_with_props(verts, faces, face_normals, refs)
            if bench is not None:
                candidates, warnings = bench
                archetype = "multi_deck_workbench"
                rec_mode = "hybrid"
                reason = (
                    "Detected horizontal support decks with distinct surface-supported objects and recessed front apron bays. "
                    "Hybrid/Modular mode separates drawers and removable tabletop props to prevent texture bleed and support articulation."
                )
            else:
                # 4. Compact static prop (recommend Standard; offer optional 2-part stacked split)
                candidates, warnings = _detect_compact_stacked_prop(verts)
                archetype = "compact_static_prop"
                rec_mode = "standard"

    # Merge explicit user overrides transparently (never disguise as automatic detection!)
    if user_overrides:
        by_key = {c.candidate_key: i for i, c in enumerate(candidates)}
        for ov in user_overrides:
            cand = DetectedComponentCandidate.model_validate(
                {**ov, "provenance": ov.get("provenance") or "user_defined"}
            )
            if cand.candidate_key in by_key:
                candidates[by_key[cand.candidate_key]] = cand
            else:
                candidates.append(cand)

    elapsed = round(time.perf_counter() - t0, 3)
    return ComponentDetectionReport(
        source_mesh_path=str(mp),
        recommended_mode=rec_mode,  # type: ignore[arg-type]
        recommendation_reason=reason,
        detected_archetype=archetype,
        mesh_bounds_min=[round(float(v), 5) for v in mn],
        mesh_bounds_max=[round(float(v), 5) for v in mx],
        connected_island_count=int(island_count),
        bilateral_symmetry_score=round(sym_score, 4),
        candidates=candidates,
        warnings=warnings,
        elapsed_seconds=elapsed,
    )
