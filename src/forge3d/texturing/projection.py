"""Universal depth-buffered multi-view reference projection engine (zero asset hardcoding).

Features:
  - Pure-NumPy loading of Blender bottom-left raw IEEE-754 float32 (.f32) position/normal/depth buffers
  - Isotropic silhouette registration (centroid + coarse-to-fine IoU optimization + manual offset/scale)
  - Exact float32 View-Z depth occlusion rejection (never projects through geometry!)
  - Silhouette erosion + bounded nearest-foreground rim snap (strict zero background bleed!)
  - Surface-angle confidence weighting max(0, dot(N, V))^p + depth-edge gradient downweighting
  - Bounded Lab cross-view color balancing & ΔE disagreement winner-take-most sharpening
  - Universal dedicated component reference precedence via AssemblyGraph cut_spec PlaneDomain/BoxDomain
  - Per-texel Provenance (0..6) and Confidence (0..1) output maps
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from forge3d.texturing.delighting import delight_reference_image
from forge3d.texturing.schemas import BoxDomain, PlaneDomain, ProjectionConfig, ReferenceViewSpec


@dataclass
class RegistrationResult:
    view_name: str
    scale_x: float
    scale_y: float
    offset_x: float
    offset_y: float
    ref_center_xy: tuple[float, float]
    sil_center_xy: tuple[float, float]
    iou_before: float
    iou_after: float
    ref_size: tuple[int, int]
    sil_size: tuple[int, int]
    edge_ncc: float = 0.0
    rotation_deg: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_name": self.view_name,
            "scale_x": round(self.scale_x, 4),
            "scale_y": round(self.scale_y, 4),
            "offset_x": round(self.offset_x, 2),
            "offset_y": round(self.offset_y, 2),
            "iou_before": round(self.iou_before, 4),
            "iou_after": round(self.iou_after, 4),
            "edge_ncc": round(self.edge_ncc, 4),
            "rotation_deg": int(self.rotation_deg),
            "ref_size": list(self.ref_size),
            "sil_size": list(self.sil_size),
        }


def load_raw_f32_buffer(f32_path: str | Path, width: int, height: int, *, flip_y: bool = True) -> np.ndarray:
    """Load raw IEEE-754 float32 RGBA bytes written by Blender into (H, W, 4) float32 array."""
    p = Path(f32_path)
    arr = np.fromfile(str(p), dtype=np.float32)
    expected = int(width) * int(height) * 4
    if arr.size != expected:
        raise ValueError(f"Unexpected .f32 size for {p}: got {arr.size} floats, expected {expected}")
    arr = arr.reshape((int(height), int(width), 4))
    if flip_y:
        arr = arr[::-1].copy()
    return arr


def _border_connected_foreground_mask(
    rgb: np.ndarray,
    *,
    lab_tol: float = 16.0,
    rgb_tol: float = 26.0,
) -> np.ndarray:
    """Isolate foreground by flood-filling border-connected background pixels.

    Preserves bright/white interior object details (e.g. ivory, eyes, white decals)
    that global color-threshold keying would incorrectly punch holes into.
    """
    h, w = rgb.shape[:2]
    b = max(2, min(8, min(h, w) // 16))
    border_samples = np.concatenate([
        rgb[:b, :].reshape(-1, 3),
        rgb[-b:, :].reshape(-1, 3),
        rgb[:, :b].reshape(-1, 3),
        rgb[:, -b:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_rgb = np.median(border_samples, axis=0)

    rgb_f = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)
    bg_lab = cv2.cvtColor((bg_rgb / 255.0).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]

    lab_dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    rgb_dist = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
    # Candidate background pixels similar to border color
    bg_cand = (lab_dist <= float(lab_tol)) & (rgb_dist <= float(rgb_tol))

    # Flood-fill strictly from image borders using connected components on bg_cand
    n_cc, labels = cv2.connectedComponents(bg_cand.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return np.ones((h, w), dtype=bool)
    edge_ids = np.unique(np.concatenate([
        labels[0, :],
        labels[h - 1, :],
        labels[:, 0],
        labels[:, w - 1],
    ]))
    edge_ids = edge_ids[edge_ids > 0]
    if edge_ids.size == 0:
        return np.ones((h, w), dtype=bool)
    bg_mask = np.isin(labels, edge_ids)
    fg = ~bg_mask

    # Guard against near-empty cutouts when an object fills almost the entire frame
    if float(np.mean(fg)) < 0.02:
        fg_fallback = (lab_dist > max(8.0, lab_tol * 0.6)) | (rgb_dist > max(12.0, rgb_tol * 0.6))
        if float(np.mean(fg_fallback)) >= 0.02:
            fg = fg_fallback
    return fg


def _exclude_interior_background_holes(
    rgb: np.ndarray,
    fg: np.ndarray,
    bg_rgb: np.ndarray,
    *,
    lab_tol: float = 15.0,
    rgb_tol: float = 24.0,
    is_rgba_cutout: bool = False,
) -> np.ndarray:
    """Remove enclosed flat background holes (e.g. gaps between spokes/handles) inside `fg`.

    Uses strict variance and boundary-contrast guards so legitimate bright object interiors
    (parchment, painted white cloth, silver highlights, eyes, specular glints) are preserved.
    """
    if not fg.any():
        return fg
    h, w = fg.shape
    fg_area = float(int(np.sum(fg)))
    rgb_f = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)
    bg_lab = cv2.cvtColor((np.asarray(bg_rgb, dtype=np.float32) / 255.0).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]

    lab_dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    rgb_dist = np.linalg.norm(rgb.astype(np.float32) - np.asarray(bg_rgb, dtype=np.float32)[None, None, :], axis=2)

    if is_rgba_cutout:
        # On RGBA cutouts, only strip pure flat opaque near-white background holes
        cand = fg & (np.min(rgb, axis=2) >= 242) & (lab_dist <= min(lab_tol, 12.0))
        max_std = 6.0
        min_edge_de = 22.0
    else:
        cand = fg & (lab_dist <= float(lab_tol)) & (rgb_dist <= float(rgb_tol))
        max_std = 10.5
        min_edge_de = 18.0

    if not cand.any():
        return fg

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return fg

    out_fg = fg.copy()
    ker_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < 16 or area > fg_area * 0.45:
            continue
        x0 = int(stats[ci, cv2.CC_STAT_LEFT])
        y0 = int(stats[ci, cv2.CC_STAT_TOP])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
        # Skip components touching the outer image border (already handled by border flood fill)
        if x0 <= 0 or y0 <= 0 or (x0 + bw) >= w or (y0 + bh) >= h:
            continue
        # Crop ROI with margin for fast per-component variance & ring contrast measurement
        pad = 6
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)
        comp_roi = labels[ry0:ry1, rx0:rx1] == ci
        rgb_roi = rgb[ry0:ry1, rx0:rx1]
        comp_std = float(np.mean(np.std(rgb_roi[comp_roi].astype(np.float32), axis=0)))
        if comp_std >= max_std:
            continue
        fg_roi = fg[ry0:ry1, rx0:rx1]
        dil = cv2.dilate(comp_roi.astype(np.uint8), ker_ring, iterations=1) > 0
        ring = dil & (~comp_roi) & fg_roi & (~cand[ry0:ry1, rx0:rx1])
        if int(np.sum(ring)) < 12:
            continue
        lab_roi = lab[ry0:ry1, rx0:rx1]
        ring_lab = np.median(lab_roi[ring], axis=0)
        hole_lab = np.median(lab_roi[comp_roi], axis=0)
        edge_de = float(np.linalg.norm(ring_lab - hole_lab))
        if edge_de >= min_edge_de:
            out_fg[ry0:ry1, rx0:rx1][comp_roi] = False
    return out_fg


def extract_reference_foreground(
    img_path: str | Path,
    *,
    erode_px: int = 3,
    alpha_threshold: int = 128,
    exclude_interior_bg_holes: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgb_u8, fg_mask_bool, eroded_fg_mask_bool) supporting RGBA & border-flood RGB.

    By default (`exclude_interior_bg_holes=False`), preserves enclosed white interior details
    (e.g., white decals, eyes, emblems). Callers handling perforated opaque RGB assets (e.g.,
    spoked wheels, handles, grates, or MV-Adapter conditioning) can pass
    `exclude_interior_bg_holes=True` to strip enclosed background openings before erosion.
    """
    with Image.open(img_path) as im:
        rgba = np.asarray(im.convert("RGBA"))
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    h, w = rgb.shape[:2]
    b = max(2, min(8, min(h, w) // 16))
    border_samples = np.concatenate([
        rgb[:b, :].reshape(-1, 3),
        rgb[-b:, :].reshape(-1, 3),
        rgb[:, :b].reshape(-1, 3),
        rgb[:, -b:].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg_rgb = np.median(border_samples, axis=0)

    is_rgba_cutout = int(alpha.min()) < 245
    if is_rgba_cutout:
        fg = alpha >= int(alpha_threshold)
        if exclude_interior_bg_holes:
            # Determine dominant transparent-adjacent/white background color safely
            hole_bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
            fg = _exclude_interior_background_holes(rgb, fg, hole_bg, is_rgba_cutout=True)
    else:
        # Opaque RGB: border-connected Lab+RGB flood fill preserves white object interiors!
        fg = _border_connected_foreground_mask(rgb, lab_tol=16.0, rgb_tol=26.0)
        if exclude_interior_bg_holes:
            fg = _exclude_interior_background_holes(rgb, fg, bg_rgb, is_rgba_cutout=False)

    # Keep only meaningful foreground components (remove stray alpha/border specks)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n_cc > 2:
        total_fg = float(max(1, int(np.sum(fg))))
        clean = np.zeros_like(fg)
        for ci in range(1, n_cc):
            if float(stats[ci, cv2.CC_STAT_AREA]) / total_fg >= 0.002:
                clean |= (labels == ci)
        fg = clean

    if erode_px > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        eroded = cv2.erode(fg.astype(np.uint8), ker, iterations=1).astype(bool)
        if not eroded.any():
            eroded = fg.copy()
    else:
        eroded = fg.copy()
    return rgb, fg, eroded


def _mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return 0.0, 0.0, float(w - 1), float(h - 1)
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter) / max(1, union)


def register_reference_to_render_silhouette(
    view_name: str,
    ref_fg_mask: np.ndarray,
    render_sil_mask: np.ndarray,
    *,
    manual_offset_xy: tuple[float, float] = (0.0, 0.0),
    manual_scale_xy: tuple[float, float] = (1.0, 1.0),
    max_scale_ratio: float = 1.24,
    ref_rgb_u8: np.ndarray | None = None,
    depth_f32: np.ndarray | None = None,
    use_edge_aware: bool = False,
    clip_side: str | None = None,
    auto_orient_90deg: bool = False,
) -> RegistrationResult:
    """Register a reference onto an orthographic render via silhouette IoU + optional interior edge NCC.

    Maps render pixel coordinates (sx, sy) -> reference pixel coordinates (rx, ry):
        rx = ref_cx + (sx - sil_cx) / scale_x - offset_x
        ry = ref_cy + (sy - sil_cy) / scale_y - offset_y

    When ``clip_side`` is set (``"bottom"``, ``"top"``, ``"left"``, or ``"right"``) for a
    ``PlaneDomain``-clipped component whose reference artwork shows the full unclipped part
    (e.g., head bust including neck), registration initializes scale from the unclipped axis,
    anchors the opposite unclipped edge, and masks IoU past the cut plane so the extra
    unclipped reference region never squashes or shifts the component's interior landmarks.
    When ``auto_orient_90deg`` is True, evaluates 0/90/180/270 deg CCW rotations (np.rot90)
    and returns ``rotation_deg`` indicating which rotation aligns best to the rendered view.
    """
    best_rot_k = 0
    if auto_orient_90deg:
        work_o = 192
        sil_o = cv2.resize(render_sil_mask.astype(np.uint8), (work_o, work_o), interpolation=cv2.INTER_NEAREST) > 0
        sx0_o, sy0_o, sx1_o, sy1_o = _mask_bbox(sil_o)
        scx_o, scy_o = 0.5 * (sx0_o + sx1_o), 0.5 * (sy0_o + sy1_o)
        sw_o, sh_o = max(1.0, sx1_o - sx0_o), max(1.0, sy1_o - sy0_o)
        dep_edge_o: np.ndarray | None = None
        dep_int_o: np.ndarray | None = None
        if depth_f32 is not None:
            z_o = cv2.resize(depth_f32.astype(np.float32), (work_o, work_o), interpolation=cv2.INTER_NEAREST)
            gxd = cv2.Sobel(z_o, cv2.CV_32F, 1, 0, ksize=3)
            gyd = cv2.Sobel(z_o, cv2.CV_32F, 0, 1, ksize=3)
            mgd = np.sqrt(gxd * gxd + gyd * gyd)
            dep_int_o = cv2.erode(sil_o.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
            mgd = np.where(dep_int_o, mgd, 0.0)
            p98d = float(np.percentile(mgd[dep_int_o], 98)) if dep_int_o.any() else 1.0
            dep_edge_o = cv2.GaussianBlur(np.clip(mgd / max(1e-5, p98d), 0.0, 1.0), (0, 0), sigmaX=1.8, sigmaY=1.8)

        best_o_score = -1.0
        for k_rot in (0, 1, 2, 3):
            m_k = np.ascontiguousarray(np.rot90(ref_fg_mask, k_rot))
            rx0_k, ry0_k, rx1_k, ry1_k = _mask_bbox(m_k)
            rcx_k, rcy_k = 0.5 * (rx0_k + rx1_k), 0.5 * (ry0_k + ry1_k)
            rw_k, rh_k = max(1.0, rx1_k - rx0_k), max(1.0, ry1_k - ry0_k)
            sc_k = 0.5 * ((sw_o / rw_k) + (sh_o / rh_k))
            M_k = np.array([[sc_k, 0.0, scx_o - rcx_k * sc_k], [0.0, sc_k, scy_o - rcy_k * sc_k]], dtype=np.float32)
            wm_k = cv2.warpAffine(m_k.astype(np.uint8), M_k, (work_o, work_o), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            iou_k = _mask_iou(wm_k, sil_o)
            ncc_k = 0.0
            if ref_rgb_u8 is not None and dep_edge_o is not None and dep_int_o is not None and dep_int_o.sum() >= 64:
                rgb_k = np.ascontiguousarray(np.rot90(ref_rgb_u8, k_rot))
                g_k = cv2.cvtColor(rgb_k, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                gxr = cv2.Sobel(g_k, cv2.CV_32F, 1, 0, ksize=3)
                gyr = cv2.Sobel(g_k, cv2.CV_32F, 0, 1, ksize=3)
                mgr = np.sqrt(gxr * gxr + gyr * gyr)
                r_er_k = cv2.erode(m_k.astype(np.uint8), np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
                mgr = cv2.GaussianBlur(np.where(r_er_k, mgr, 0.0), (0, 0), sigmaX=1.8, sigmaY=1.8)
                wr_k = cv2.warpAffine(mgr, M_k, (work_o, work_o), flags=cv2.INTER_LINEAR, borderValue=0.0)
                a_v = wr_k[dep_int_o] - wr_k[dep_int_o].mean()
                b_v = dep_edge_o[dep_int_o] - dep_edge_o[dep_int_o].mean()
                den_v = float(np.linalg.norm(a_v) * np.linalg.norm(b_v))
                if den_v > 1e-6:
                    ncc_k = float(np.clip(np.dot(a_v, b_v) / den_v, 0.0, 1.0))
            # Mild tie-break keeps k=0 on rotationally symmetric silhouettes
            score_k = 0.72 * iou_k + 0.28 * ncc_k + (0.015 if k_rot == 0 else 0.0)
            if score_k > best_o_score:
                best_o_score = score_k
                best_rot_k = k_rot

        if best_rot_k != 0:
            ref_fg_mask = np.ascontiguousarray(np.rot90(ref_fg_mask, best_rot_k))
            if ref_rgb_u8 is not None:
                ref_rgb_u8 = np.ascontiguousarray(np.rot90(ref_rgb_u8, best_rot_k))

    rh, rw = ref_fg_mask.shape
    sh, sw = render_sil_mask.shape
    rx0, ry0, rx1, ry1 = _mask_bbox(ref_fg_mask)
    sx0, sy0, sx1, sy1 = _mask_bbox(render_sil_mask)

    ref_cx, ref_cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
    sil_cx, sil_cy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
    ref_w, ref_h = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)
    sil_w, sil_h = max(1.0, sx1 - sx0), max(1.0, sy1 - sy0)

    # Work at 256px resolution for ultra-fast deterministic coarse-to-fine IoU + edge optimization
    work = 256
    sil_ds = cv2.resize(render_sil_mask.astype(np.uint8), (work, work), interpolation=cv2.INTER_NEAREST) > 0
    ws_x, ws_y = float(work) / max(1.0, float(sw)), float(work) / max(1.0, float(sh))
    ref_u8 = ref_fg_mask.astype(np.uint8)

    # Optional cut-plane-aware isotropic initialization & IoU evaluation mask
    valid_zone: np.ndarray | None = None
    eff_max_ratio = float(max_scale_ratio)
    if clip_side in ("bottom", "top"):
        iso_s = sil_w / ref_w
        eff_max_ratio = min(eff_max_ratio, 1.18)
        valid_zone = np.zeros((work, work), dtype=bool)
        if clip_side == "bottom":
            cut_y = int(np.clip(round((sy1 - 4.0) * ws_y), 1, work))
            valid_zone[:cut_y, :] = True
        else:
            cut_y = int(np.clip(round((sy0 + 4.0) * ws_y), 0, work - 1))
            valid_zone[cut_y:, :] = True
    elif clip_side in ("left", "right"):
        iso_s = sil_h / ref_h
        eff_max_ratio = min(eff_max_ratio, 1.18)
        valid_zone = np.zeros((work, work), dtype=bool)
        if clip_side == "left":
            cut_x = int(np.clip(round((sx0 + 4.0) * ws_x), 0, work - 1))
            valid_zone[:, cut_x:] = True
        else:
            cut_x = int(np.clip(round((sx1 - 4.0) * ws_x), 1, work))
            valid_zone[:, :cut_x] = True
    else:
        # Initial isotropic fit matching average extent (robust against tail/wing/limb width variance)
        iso_s = 0.5 * ((sil_w / ref_w) + (sil_h / ref_h))

    # Optional interior contour edge maps (never double-counting outer silhouette)
    edge_enabled = bool(use_edge_aware and ref_rgb_u8 is not None and depth_f32 is not None)
    ref_edge: np.ndarray | None = None
    dep_edge: np.ndarray | None = None
    dep_int_mask: np.ndarray | None = None
    if edge_enabled:
        assert ref_rgb_u8 is not None and depth_f32 is not None
        gray = cv2.cvtColor(ref_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx_r = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_r = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_r = np.sqrt(gx_r * gx_r + gy_r * gy_r)
        r_er = cv2.erode(ref_u8, np.ones((9, 9), dtype=np.uint8), iterations=1) > 0
        mag_r = np.where(r_er, mag_r, 0.0)
        ref_edge = cv2.GaussianBlur(mag_r, (0, 0), sigmaX=2.0, sigmaY=2.0)

        z_ds = cv2.resize(depth_f32.astype(np.float32), (work, work), interpolation=cv2.INTER_NEAREST)
        gx_d = cv2.Sobel(z_ds, cv2.CV_32F, 1, 0, ksize=3)
        gy_d = cv2.Sobel(z_ds, cv2.CV_32F, 0, 1, ksize=3)
        mag_d = np.sqrt(gx_d * gx_d + gy_d * gy_d)
        dep_int_mask = cv2.erode(sil_ds.astype(np.uint8), np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
        if valid_zone is not None:
            dep_int_mask = dep_int_mask & valid_zone
        mag_d = np.where(dep_int_mask, mag_d, 0.0)
        p98 = float(np.percentile(mag_d[dep_int_mask], 98)) if dep_int_mask.any() else 1.0
        mag_d = np.clip(mag_d / max(1e-5, p98), 0.0, 1.0)
        dep_edge = cv2.GaussianBlur(mag_d, (0, 0), sigmaX=2.0, sigmaY=2.0)

    def _edge_ncc(M: np.ndarray) -> float:
        if not edge_enabled or ref_edge is None or dep_edge is None or dep_int_mask is None:
            return 0.0
        w_e = cv2.warpAffine(ref_edge, M, (work, work), flags=cv2.INTER_LINEAR, borderValue=0.0)
        a = w_e[dep_int_mask]
        b = dep_edge[dep_int_mask]
        if a.size < 64:
            return 0.0
        a = a - a.mean()
        b = b - b.mean()
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if den < 1e-6:
            return 0.0
        return float(np.clip(np.dot(a, b) / den, 0.0, 1.0))

    def _anchor_ox(sc_x: float) -> float:
        if clip_side == "left":
            return float((ref_cx - rx1) + (sx1 - sil_cx) / max(1e-6, sc_x))
        if clip_side == "right":
            return float((ref_cx - rx0) + (sx0 - sil_cx) / max(1e-6, sc_x))
        return 0.0

    def _anchor_oy(sc_y: float) -> float:
        if clip_side == "bottom":
            return float((ref_cy - ry0) + (sy0 - sil_cy) / max(1e-6, sc_y))
        if clip_side == "top":
            return float((ref_cy - ry1) + (sy1 - sil_cy) / max(1e-6, sc_y))
        return 0.0

    sil_masked = (sil_ds & valid_zone) if valid_zone is not None else sil_ds

    def _warp_score(sc_x: float, sc_y: float, ox: float, oy: float) -> tuple[float, float, float]:
        tx = sil_cx * ws_x + (ox - ref_cx) * sc_x * ws_x
        ty = sil_cy * ws_y + (oy - ref_cy) * sc_y * ws_y
        M = np.array([[sc_x * ws_x, 0.0, tx], [0.0, sc_y * ws_y, ty]], dtype=np.float32)
        warped = cv2.warpAffine(ref_u8, M, (work, work), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        if valid_zone is not None:
            warped = warped & valid_zone
        iou = _mask_iou(warped, sil_masked)
        ncc = _edge_ncc(M) if edge_enabled else 0.0
        comb = (0.72 * iou + 0.28 * ncc) if edge_enabled else iou
        return comb, iou, ncc

    base_sx = iso_s * float(manual_scale_xy[0])
    base_sy = iso_s * float(manual_scale_xy[1])
    base_ox = float(manual_offset_xy[0]) + _anchor_ox(base_sx)
    base_oy = float(manual_offset_xy[1]) + _anchor_oy(base_sy)
    sc0, iou_before, ncc0 = _warp_score(base_sx, base_sy, base_ox, base_oy)

    best = (sc0, iou_before, ncc0, base_sx, base_sy, base_ox, base_oy)
    # Coarse search allowing modest aspect ratio correction for AI geometry vs reference proportions
    f_grid = (0.90, 0.94, 0.98, 1.02, 1.06, 1.10) if clip_side else (0.90, 0.96, 1.0, 1.04, 1.10)
    a_grid = (0.96, 1.0, 1.04) if clip_side else (0.92, 1.0, 1.08)
    doy_grid = (-0.06, -0.03, 0.0, 0.03, 0.06) if clip_side else (-0.04, 0.0, 0.04)
    dox_grid = (-0.06, -0.03, 0.0, 0.03, 0.06) if clip_side in ("left", "right") else (-0.04, 0.0, 0.04)
    for f_iso in f_grid:
        for aspect in a_grid:
            sc_x = float(np.clip(base_sx * f_iso * aspect, base_sx / eff_max_ratio, base_sx * eff_max_ratio))
            sc_y = float(np.clip(base_sy * f_iso / aspect, base_sy / eff_max_ratio, base_sy * eff_max_ratio))
            anc_ox = float(manual_offset_xy[0]) + _anchor_ox(sc_x)
            anc_oy = float(manual_offset_xy[1]) + _anchor_oy(sc_y)
            for dox in dox_grid:
                for doy in doy_grid:
                    ox = anc_ox + dox * ref_w
                    oy = anc_oy + doy * ref_h
                    comb, iou, ncc = _warp_score(sc_x, sc_y, ox, oy)
                    if comb > best[0]:
                        best = (comb, iou, ncc, sc_x, sc_y, ox, oy)

    # Fine local refinement around best coarse match
    _, _, _, bsx, bsy, box, boy = best
    sc_fine = (-0.025, 0.0, 0.025) if clip_side else (-0.03, 0.0, 0.03)
    for dsc in sc_fine:
        for dsy in sc_fine:
            sc_x = float(np.clip(bsx * (1.0 + dsc), base_sx / eff_max_ratio, base_sx * eff_max_ratio))
            sc_y = float(np.clip(bsy * (1.0 + dsy), base_sy / eff_max_ratio, base_sy * eff_max_ratio))
            for dox in (-0.02, -0.008, 0.0, 0.008, 0.02):
                for doy in (-0.02, -0.008, 0.0, 0.008, 0.02):
                    ox = box + dox * ref_w
                    oy = boy + doy * ref_h
                    comb, iou, ncc = _warp_score(sc_x, sc_y, ox, oy)
                    if comb > best[0]:
                        best = (comb, iou, ncc, sc_x, sc_y, ox, oy)

    return RegistrationResult(
        view_name=view_name,
        scale_x=best[3],
        scale_y=best[4],
        offset_x=best[5],
        offset_y=best[6],
        ref_center_xy=(ref_cx, ref_cy),
        sil_center_xy=(sil_cx, sil_cy),
        iou_before=iou_before,
        iou_after=best[1],
        edge_ncc=best[2],
        rotation_deg=int(best_rot_k * 90),
        ref_size=(rw, rh),
        sil_size=(sw, sh),
    )


def register_dis_optical_flow(
    ref_rgb_u8: np.ndarray,
    ref_fg_mask: np.ndarray,
    depth_f32: np.ndarray,
    sil_mask: np.ndarray,
    reg: RegistrationResult,
    *,
    work_res: int = 384,
    max_flow_px: float = 10.0,
    max_fb_err_px: float = 2.5,
    min_jacobian: float = 0.40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute guarded, low-frequency DIS optical flow aligning affine-warped ref to render.

    Returns ``(flow_dx, flow_dy, certainty)`` in render-pixel units at ``sil_mask.shape``.
    Zeroes flow wherever forward-backward error exceeds ``max_fb_err_px``, outside the
    eroded silhouette overlap, or where Jacobian determinant indicates folding/tearing.
    """
    sh, sw = sil_mask.shape
    zero_dx = np.zeros((sh, sw), dtype=np.float32)
    zero_dy = np.zeros((sh, sw), dtype=np.float32)
    zero_cert = np.zeros((sh, sw), dtype=np.float32)
    if not hasattr(cv2, "DISOpticalFlow_create"):
        return zero_dx, zero_dy, zero_cert

    ws = float(work_res) / max(1.0, float(sw))
    hs = float(work_res) / max(1.0, float(sh))

    # Build affine matrix mapping reference -> work_res render grid
    tx = reg.sil_center_xy[0] * ws + (reg.offset_x - reg.ref_center_xy[0]) * reg.scale_x * ws
    ty = reg.sil_center_xy[1] * hs + (reg.offset_y - reg.ref_center_xy[1]) * reg.scale_y * hs
    M = np.array([[reg.scale_x * ws, 0.0, tx], [0.0, reg.scale_y * hs, ty]], dtype=np.float32)

    ref_gray = cv2.cvtColor(ref_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ref_gx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
    ref_gy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
    ref_edge = np.sqrt(ref_gx * ref_gx + ref_gy * ref_gy)
    ref_p95 = float(np.percentile(ref_edge[ref_fg_mask], 95)) if ref_fg_mask.any() else 1.0
    ref_cue = np.clip(0.55 * ref_gray + 0.45 * np.clip(ref_edge / max(1e-4, ref_p95), 0.0, 1.0), 0.0, 1.0)
    ref_w = cv2.warpAffine(ref_cue, M, (work_res, work_res), flags=cv2.INTER_LINEAR, borderValue=0.0)
    rfg_w = cv2.warpAffine(ref_fg_mask.astype(np.uint8), M, (work_res, work_res), flags=cv2.INTER_NEAREST, borderValue=0) > 0

    # Target geometry cue from depth relief + normalized depth edges
    z_ds = cv2.resize(depth_f32.astype(np.float32), (work_res, work_res), interpolation=cv2.INTER_LINEAR)
    sil_ds = cv2.resize(sil_mask.astype(np.uint8), (work_res, work_res), interpolation=cv2.INTER_NEAREST) > 0
    z_gx = cv2.Sobel(z_ds, cv2.CV_32F, 1, 0, ksize=3)
    z_gy = cv2.Sobel(z_ds, cv2.CV_32F, 0, 1, ksize=3)
    z_grad = np.sqrt(z_gx * z_gx + z_gy * z_gy)
    z_valid = sil_ds & np.isfinite(z_ds)
    if not z_valid.any():
        return zero_dx, zero_dy, zero_cert
    z_p95 = float(np.percentile(z_grad[z_valid], 95)) if z_valid.any() else 1.0
    z_nrm_edge = np.clip(z_grad / max(1e-4, z_p95), 0.0, 1.0)
    z_lo, z_hi = np.percentile(z_ds[z_valid], [5, 95])
    z_relief = np.clip(1.0 - (z_ds - z_lo) / max(1e-4, z_hi - z_lo), 0.0, 1.0)
    tgt_cue = np.where(sil_ds, 0.50 * z_relief + 0.50 * z_nrm_edge, 0.0)

    overlap = cv2.erode((sil_ds & rfg_w).astype(np.uint8), np.ones((11, 11), dtype=np.uint8), iterations=1) > 0
    if int(np.sum(overlap)) < 256:
        return zero_dx, zero_dy, zero_cert

    tgt_u8 = np.clip(np.round(tgt_cue * 255.0), 0, 255).astype(np.uint8)
    ref_u8 = np.clip(np.round(ref_w * 255.0), 0, 255).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(2)
    flow_fwd = dis.calc(tgt_u8, ref_u8, None)  # maps tgt -> ref
    flow_bwd = dis.calc(ref_u8, tgt_u8, None)  # maps ref -> tgt

    # Forward-backward round-trip consistency check
    yy, xx = np.mgrid[0:work_res, 0:work_res].astype(np.float32)
    rx_m = np.clip(xx + flow_fwd[:, :, 0], 0.0, float(work_res - 1))
    ry_m = np.clip(yy + flow_fwd[:, :, 1], 0.0, float(work_res - 1))
    bwd_s = cv2.remap(flow_bwd, rx_m, ry_m, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    fb_err = np.linalg.norm(flow_fwd + bwd_s, axis=2)

    # Low-frequency Gaussian smoothing ensures strictly gentle elastic alignment (no feature tearing!)
    fx = cv2.GaussianBlur(flow_fwd[:, :, 0], (0, 0), sigmaX=5.0, sigmaY=5.0)
    fy = cv2.GaussianBlur(flow_fwd[:, :, 1], (0, 0), sigmaX=5.0, sigmaY=5.0)

    # Clamp displacement magnitude in work_res units
    work_max = float(max_flow_px) * ws
    mag = np.sqrt(fx * fx + fy * fy)
    scale_cl = np.where(mag > work_max, work_max / np.maximum(mag, 1e-6), 1.0)
    fx *= scale_cl
    fy *= scale_cl

    # Jacobian determinant guard prevents any folding/inversion across unrelated features
    dfx_dx = np.gradient(fx, axis=1)
    dfx_dy = np.gradient(fx, axis=0)
    dfy_dx = np.gradient(fy, axis=1)
    dfy_dy = np.gradient(fy, axis=0)
    jac = (1.0 + dfx_dx) * (1.0 + dfy_dy) - dfx_dy * dfy_dx

    work_fb = float(max_fb_err_px) * ws
    good = overlap & (fb_err <= work_fb) & (jac >= float(min_jacobian))
    cert_w = np.where(good, np.clip(1.0 - fb_err / max(1e-4, work_fb), 0.0, 1.0), 0.0).astype(np.float32)
    # Feather certainty smoothly at boundaries
    cert_w = cv2.GaussianBlur(cert_w, (0, 0), sigmaX=3.0, sigmaY=3.0) * overlap.astype(np.float32)
    fx *= cert_w
    fy *= cert_w

    # Upsample to full render pixel coordinates
    fdx_full = cv2.resize(fx, (sw, sh), interpolation=cv2.INTER_LINEAR) / max(1e-6, ws)
    fdy_full = cv2.resize(fy, (sw, sh), interpolation=cv2.INTER_LINEAR) / max(1e-6, hs)
    cert_full = np.clip(cv2.resize(cert_w, (sw, sh), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    return fdx_full.astype(np.float32), fdy_full.astype(np.float32), cert_full.astype(np.float32)


def _eval_domain_mask(
    pos_ws: np.ndarray,
    valid_mask: np.ndarray,
    domain: PlaneDomain | BoxDomain | None,
) -> np.ndarray:
    """Evaluate smooth [0, 1] membership mask for an oriented plane or AABB domain."""
    if domain is None:
        return valid_mask.astype(np.float32)
    h, w = valid_mask.shape
    mask = np.zeros((h, w), dtype=np.float32)
    if not valid_mask.any():
        return mask

    pts = pos_ws[valid_mask]
    cw = max(1e-5, float(domain.collar_width))
    if isinstance(domain, PlaneDomain):
        orig = np.asarray(domain.origin, dtype=np.float32)
        nrm = np.asarray(domain.normal, dtype=np.float32)
        nrm = nrm / max(1e-8, float(np.linalg.norm(nrm)))
        sign = 1.0 if domain.keep_side == "positive" else -1.0
        sd = np.dot(pts - orig[None, :], nrm) * sign
        t = np.clip((sd + 0.5 * cw) / cw, 0.0, 1.0)
        # Hermite smoothstep for seamless feathering across collar band
        mask[valid_mask] = t * t * (3.0 - 2.0 * t)
    else:
        bmin = np.asarray(domain.bounds_min, dtype=np.float32)
        bmax = np.asarray(domain.bounds_max, dtype=np.float32)
        # Signed distance inside box (positive inside, negative outside)
        d_lo = pts - bmin[None, :]
        d_hi = bmax[None, :] - pts
        sd = np.min(np.minimum(d_lo, d_hi), axis=1)
        t = np.clip((sd + 0.5 * cw) / cw, 0.0, 1.0)
        mask[valid_mask] = t * t * (3.0 - 2.0 * t)
    # Apply optional exclude_aabbs (e.g. AssemblyGraph cut_spec.protected_aabbs)
    if domain.exclude_aabbs:
        for box in domain.exclude_aabbs:
            bmin = box.get("min") or box.get("bounds_min")
            bmax = box.get("max") or box.get("bounds_max")
            if bmin and bmax:
                in_ex = (
                    (pos_ws[:, :, 0] >= bmin[0]) & (pos_ws[:, :, 0] <= bmax[0])
                    & (pos_ws[:, :, 1] >= bmin[1]) & (pos_ws[:, :, 1] <= bmax[1])
                    & (pos_ws[:, :, 2] >= bmin[2]) & (pos_ws[:, :, 2] <= bmax[2])
                )
                mask[in_ex] = 0.0
    return mask


def _nearest_interior_map(eroded_fg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute distance transform & nearest eroded-foreground pixel indices (zero background bleed!)."""
    # OpenCV distanceTransformWithLabels gives label ID of closest zero pixel -> invert mask
    inv = (~eroded_fg).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    # Build label -> (y, x) lookup table
    ys, xs = np.nonzero(eroded_fg)
    if len(ys) == 0:
        return dist, np.zeros((*eroded_fg.shape, 2), dtype=np.int32)
    lut_y = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lut_x = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    fg_lbls = labels[ys, xs]
    lut_y[fg_lbls] = ys
    lut_x[fg_lbls] = xs
    nn = np.stack([lut_y[labels], lut_x[labels]], axis=2)
    return dist.astype(np.float32), nn


def _sample_bilinear_rgb(img: np.ndarray, rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear sampling of (H, W, 3) float32 image at float coords (rx, ry)."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(rx).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(ry).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx = np.clip(rx - x0, 0.0, 1.0).astype(np.float32)[:, None]
    fy = np.clip(ry - y0, 0.0, 1.0).astype(np.float32)[:, None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def _project_domain_views(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    island_mask: np.ndarray,
    view_specs: list[ReferenceViewSpec],
    cameras_data: dict[str, Any],
    *,
    bbox_diag: float,
    config: ProjectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    """Project one domain's views (all global OR one dedicated component) onto UV space.

    Returns
    -------
    rgb_f32: (H, W, 3) blended sRGB in [0, 1]
    weight_sum: (H, W) float32 accumulated weight
    obs_mask: (H, W) bool direct-observed mask
    contrib_count: (H, W) uint8 count of views contributing significantly
    disagree_mask: (H, W) bool high Lab ΔE disagreement across views
    reg_info: per-view registration diagnostic dicts
    """
    h, w = island_mask.shape
    ys, xs = np.nonzero(island_mask)
    n_px = len(ys)
    rgb_out = np.zeros((h, w, 3), dtype=np.float32)
    wsum_out = np.zeros((h, w), dtype=np.float32)
    obs_out = np.zeros((h, w), dtype=bool)
    cnt_out = np.zeros((h, w), dtype=np.uint8)
    dis_out = np.zeros((h, w), dtype=bool)
    excl_occ_out = np.zeros((h, w), dtype=bool)
    reg_info: dict[str, dict[str, Any]] = {}
    if n_px == 0 or not view_specs:
        return rgb_out, wsum_out, obs_out, cnt_out, dis_out, reg_info

    pts = pos_ws[ys, xs]  # (N, 3)
    nms = nrm_ws[ys, xs]  # (N, 3)
    n_len = np.linalg.norm(nms, axis=1, keepdims=True)
    nms_u = np.where(n_len > 1e-6, nms / np.maximum(n_len, 1e-6), 0.0)
    valid_n = (n_len[:, 0] > 0.5) & np.all(np.isfinite(pts), axis=1) & np.all(np.isfinite(nms_u), axis=1)

    cams = cameras_data.get("cameras") or {}
    # Scale depth occlusion tolerances to the CURRENT domain's actual extent (e.g., head vs full body!)
    # so small high-relief components never inherit oversized full-body tolerances that leak through features.
    dom_bmin = cameras_data.get("bbox_min")
    dom_bmax = cameras_data.get("bbox_max")
    if isinstance(dom_bmin, list) and isinstance(dom_bmax, list) and len(dom_bmin) == 3 and len(dom_bmax) == 3:
        dom_diag = float(
            ((dom_bmax[0] - dom_bmin[0]) ** 2 + (dom_bmax[1] - dom_bmin[1]) ** 2 + (dom_bmax[2] - dom_bmin[2]) ** 2) ** 0.5
        )
        eff_diag = min(float(bbox_diag), max(1e-4, dom_diag))
    else:
        eff_diag = max(1e-4, float(bbox_diag))
    depth_tol = float(config.depth_tolerance_ratio) * eff_diag
    depth_grad_tol = float(config.depth_edge_grad_ratio) * eff_diag

    per_view_samples: list[dict[str, Any]] = []

    for vspec in view_specs:
        vname = vspec.view_name
        cam = cams.get(vname)
        if cam is None:
            continue
        res = int(cam["resolution"])
        ortho_scale = float(cam["ortho_scale"])
        mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
        view_dir = np.asarray(cam["view_dir_ws"], dtype=np.float32)
        view_dir = view_dir / max(1e-8, float(np.linalg.norm(view_dir)))

        # Load exact float32 depth buffer & rendered silhouette (flip Blender bottom-left -> top-left!)
        depth_rgba = load_raw_f32_buffer(cam["depth_f32_path"], res, res, flip_y=True)
        z_buf = depth_rgba[:, :, 0]
        hit_buf = depth_rgba[:, :, 3] > 0.5
        # Depth edge gradient for downweighting silhouettes/grazing occlusion edges
        gx = np.abs(np.diff(z_buf, axis=1, prepend=z_buf[:, :1]))
        gy = np.abs(np.diff(z_buf, axis=0, prepend=z_buf[:1, :]))
        z_grad = np.maximum(gx, gy)

        with Image.open(cam["silhouette_png_path"]) as sim:
            sil_mask = np.asarray(sim.convert("RGB"))[:, :, 0] > 127

        # Load & lightly delight reference view (strict specular glare reduction only!)
        ref_rgb_raw, ref_fg, ref_eroded = extract_reference_foreground(
            vspec.image_path,
            erode_px=config.silhouette_erode_px,
            exclude_interior_bg_holes=True,
        )
        ref_rgb_u8 = delight_reference_image(
            ref_rgb_raw,
            ref_fg,
            specular_strength=config.delight_specular_strength,
        )
        ref_rgb_f = ref_rgb_u8.astype(np.float32) / 255.0

        # Derive analytical clip_side when a PlaneDomain truncates a component whose ref is unclipped
        clip_side: str | None = None
        if isinstance(vspec.component_domain, PlaneDomain):
            n_w = np.asarray(vspec.component_domain.normal, dtype=np.float32)
            n_w = n_w / max(1e-8, float(np.linalg.norm(n_w)))
            if vspec.component_domain.keep_side != "positive":
                n_w = -n_w
            n_cam = mwi[:3, :3] @ n_w
            if n_cam[1] > 0.5:
                clip_side = "bottom"
            elif n_cam[1] < -0.5:
                clip_side = "top"
            elif n_cam[0] > 0.5:
                clip_side = "left"
            elif n_cam[0] < -0.5:
                clip_side = "right"

        # Register reference foreground silhouette (+ optional 90-deg auto-orient & edge NCC) onto rendered ortho view
        is_polar_view = vname in ("top", "bottom", "mvadapter_top", "mvadapter_bottom")
        reg = register_reference_to_render_silhouette(
            vname,
            ref_fg,
            sil_mask,
            manual_offset_xy=(float(vspec.manual_offset_xy[0]), float(vspec.manual_offset_xy[1])),
            manual_scale_xy=(float(vspec.manual_scale_xy[0]), float(vspec.manual_scale_xy[1])),
            ref_rgb_u8=ref_rgb_u8,
            depth_f32=z_buf,
            use_edge_aware=bool(config.use_edge_aware_registration) or is_polar_view,
            clip_side=clip_side,
            auto_orient_90deg=is_polar_view,
        )
        if reg.rotation_deg:
            k_rot = (reg.rotation_deg // 90) % 4
            if k_rot:
                ref_rgb_u8 = np.ascontiguousarray(np.rot90(ref_rgb_u8, k_rot))
                ref_fg = np.ascontiguousarray(np.rot90(ref_fg, k_rot))
                ref_eroded = np.ascontiguousarray(np.rot90(ref_eroded, k_rot))
                ref_rgb_f = np.ascontiguousarray(np.rot90(ref_rgb_f, k_rot))
        reg_info[f"{vspec.domain_id}:{vname}"] = reg.to_dict()

        # Optional removable-attachment occluder mask (strictly excludes host texels behind mounted parts!)
        occ_dil_mask: np.ndarray | None = None
        occ_p_str = str(cam.get("occluder_mask_png_path") or "")
        if occ_p_str and Path(occ_p_str).exists():
            with Image.open(occ_p_str) as oim:
                occ_raw = (np.asarray(oim.convert("RGB"))[:, :, 0] > 127).astype(np.uint8)
            dil_px = int(getattr(config, "occluder_dilate_px", 0) or 0)
            if dil_px > 0:
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_px + 1, 2 * dil_px + 1))
                occ_dil_mask = cv2.dilate(occ_raw, ker, iterations=1) > 0
            else:
                occ_dil_mask = occ_raw > 0

        # Optional constrained DIS optical flow warp (strict FB consistency + Jacobian guards)
        flow_dx_map: np.ndarray | None = None
        flow_dy_map: np.ndarray | None = None
        flow_cert_map: np.ndarray | None = None
        if bool(getattr(config, "enable_dis_flow_registration", False)):
            flow_dx_map, flow_dy_map, flow_cert_map = register_dis_optical_flow(
                ref_rgb_u8,
                ref_fg,
                z_buf,
                sil_mask,
                reg,
                max_flow_px=float(getattr(config, "dis_flow_max_px", 10.0)),
                max_fb_err_px=float(getattr(config, "dis_flow_max_fb_err_px", 2.5)),
                min_jacobian=float(getattr(config, "dis_flow_min_jacobian", 0.40)),
            )
            reg_info[f"{vspec.domain_id}:{vname}"]["dis_flow_mean_cert"] = round(float(np.mean(flow_cert_map[sil_mask])) if sil_mask.any() else 0.0, 4)

        # Normalized feature-edge gradient map for primary-view seam avoidance
        gray_p = cv2.cvtColor(ref_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx_p = cv2.Sobel(gray_p, cv2.CV_32F, 1, 0, ksize=3)
        gy_p = cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3)
        grad_p = np.sqrt(gx_p * gx_p + gy_p * gy_p)
        gp95 = float(np.percentile(grad_p[ref_fg], 95)) if ref_fg.any() else 1.0
        feat_grad_norm = np.clip(grad_p / max(1e-4, gp95), 0.0, 1.0)

        dist_to_fg, nn_idx = _nearest_interior_map(ref_eroded)

        # Transform world positions into Blender camera space (camera looks down -Z, +X right, +Y up)
        p_cam = pts @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        u_norm = p_cam[:, 0] / ortho_scale + 0.5
        v_norm = 0.5 - p_cam[:, 1] / ortho_scale  # flip to top-left image coordinates
        z_view = -p_cam[:, 2]

        sx = u_norm * (res - 1)
        sy = v_norm * (res - 1)
        sxi = np.round(sx).astype(np.int32)
        syi = np.round(sy).astype(np.int32)
        in_cam = (sxi >= 0) & (sxi < res) & (syi >= 0) & (syi < res)

        ndotv = np.sum(nms_u * view_dir[None, :], axis=1)
        vis = valid_n & in_cam & (ndotv >= float(config.min_ndotv))

        # Exact float32 View-Z depth occlusion test (using min depth in 3x3 neighborhood avoids jagged false-reject)
        occ_ok = np.zeros(n_px, dtype=bool)
        edge_w = np.ones(n_px, dtype=np.float32)
        vi = np.nonzero(vis)[0]
        if len(vi) > 0:
            x_v, y_v = sxi[vi], syi[vi]
            # 3x3 min valid depth gives tight grazing tolerance without allowing bleed-through
            z_ref = z_buf[y_v, x_v]
            h_ref = hit_buf[y_v, x_v]
            zg = z_grad[y_v, x_v]
            ok_d = h_ref & ((z_view[vi] - z_ref) <= depth_tol)
            if occ_dil_mask is not None:
                behind_att = occ_dil_mask[y_v, x_v]
                if behind_att.any():
                    occ_vi = vi[behind_att]
                    excl_occ_out[ys[occ_vi], xs[occ_vi]] = True
                ok_d = ok_d & (~behind_att)
            occ_ok[vi] = ok_d
            # Downweight pixels right on a depth discontinuity edge
            edge_w[vi] = np.where(zg > depth_grad_tol, 0.25, 1.0)

        # Map rendered ortho pixel -> registered reference pixel (+ optional guarded DIS flow offset)
        rh, rw = ref_rgb_f.shape[:2]
        sx_warped = sx
        sy_warped = sy
        if flow_dx_map is not None and flow_dy_map is not None:
            sx_warped = sx + flow_dx_map[np.clip(syi, 0, res - 1), np.clip(sxi, 0, res - 1)]
            sy_warped = sy + flow_dy_map[np.clip(syi, 0, res - 1), np.clip(sxi, 0, res - 1)]
        rx = reg.ref_center_xy[0] + (sx_warped - reg.sil_center_xy[0]) / max(1e-5, reg.scale_x) - reg.offset_x
        ry = reg.ref_center_xy[1] + (sy_warped - reg.sil_center_xy[1]) / max(1e-5, reg.scale_y) - reg.offset_y
        rxi = np.clip(np.round(rx).astype(np.int32), 0, rw - 1)
        ryi = np.clip(np.round(ry).astype(np.int32), 0, rh - 1)
        in_ref_bounds = (rx >= 0.0) & (rx <= rw - 1.0) & (ry >= 0.0) & (ry <= rh - 1.0)

        cand_idx = np.nonzero(occ_ok & in_ref_bounds)[0]
        if len(cand_idx) == 0:
            continue

        rx_c, ry_c = rx[cand_idx], ry[cand_idx]
        rxi_c, ryi_c = rxi[cand_idx], ryi[cand_idx]
        inside_eroded = ref_eroded[ryi_c, rxi_c]
        d_fg = dist_to_fg[ryi_c, rxi_c]

        # Strict zero background bleed: keep inside eroded foreground OR bounded snap to nearest interior pixel
        keep_snap = (~inside_eroded) & (d_fg <= float(config.max_silhouette_snap_px))
        keep_local = inside_eroded | keep_snap
        if not keep_local.any():
            continue

        kept_px_idx = cand_idx[keep_local]
        use_snap = keep_snap[keep_local]
        rx_k = rx_c[keep_local].copy()
        ry_k = ry_c[keep_local].copy()
        if use_snap.any():
            sy_nn = nn_idx[ryi_c[keep_local][use_snap], rxi_c[keep_local][use_snap], 0].astype(np.float32)
            sx_nn = nn_idx[ryi_c[keep_local][use_snap], rxi_c[keep_local][use_snap], 1].astype(np.float32)
            rx_k[use_snap] = sx_nn
            ry_k[use_snap] = sy_nn

        sampled_rgb = _sample_bilinear_rgb(ref_rgb_f, rx_k, ry_k)
        sampled_grad = feat_grad_norm[
            np.clip(np.round(ry_k).astype(np.int32), 0, rh - 1),
            np.clip(np.round(rx_k).astype(np.int32), 0, rw - 1),
        ].astype(np.float32)
        ang_w = np.power(np.clip(ndotv[kept_px_idx], 0.0, 1.0), float(config.angle_power))
        d_fg_kept = d_fg[keep_local]
        snap_w = np.where(use_snap, np.exp(-d_fg_kept / 2.5) * 0.14, 1.0).astype(np.float32)
        # Extra grazing-angle penalty near background / interior-hole rims (prevents spoke-side white bleed)
        grazing_rim = use_snap & (ndotv[kept_px_idx] < 0.30)
        snap_w = np.where(grazing_rim, snap_w * 0.15, snap_w).astype(np.float32)
        w_k = (ang_w * edge_w[kept_px_idx] * snap_w * float(vspec.weight_multiplier)).astype(np.float32)
        score_k = (
            np.clip(ndotv[kept_px_idx], 0.0, 1.0)
            * np.where(use_snap, 0.25, 1.0)
            * np.where(edge_w[kept_px_idx] < 0.5, 0.6, 1.0)
            * (0.75 + 0.25 * float(reg.iou_after))
            * float(vspec.weight_multiplier)
        ).astype(np.float32)

        per_view_samples.append(
            {
                "view_name": vname,
                "domain_id": vspec.domain_id,
                "px_idx": kept_px_idx,
                "rgb": sampled_rgb,
                "weight": w_k,
                "score": score_k,
                "ndotv": ndotv[kept_px_idx].astype(np.float32),
                "use_snap": use_snap.astype(bool),
                "edge_w": edge_w[kept_px_idx].astype(np.float32),
                "feat_grad": sampled_grad,
            }
        )
        cov_key = f"{vspec.domain_id}:{vname}"
        if cov_key in reg_info:
            reg_info[cov_key]["uv_coverage_pct"] = round(100.0 * float(len(kept_px_idx)) / max(1, n_px), 2)

    if not per_view_samples:
        return rgb_out, wsum_out, obs_out, cnt_out, dis_out, reg_info

    # Bounded Lab cross-view exposure/white-balance normalization anchored to first/front view
    if config.enable_color_balancing and len(per_view_samples) > 1:
        anchor_idx = next((i for i, v in enumerate(per_view_samples) if v["view_name"] == "front"), 0)
        anc = per_view_samples[anchor_idx]
        anc_lab_full = np.full((n_px, 3), np.nan, dtype=np.float32)
        anc_lab = cv2.cvtColor(anc["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
        anc_lab_full[anc["px_idx"]] = anc_lab
        for i, vs in enumerate(per_view_samples):
            if i == anchor_idx:
                continue
            lab_v = cv2.cvtColor(vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
            ref_ov = anc_lab_full[vs["px_idx"]]
            ov_mask = np.isfinite(ref_ov[:, 0])
            if int(np.sum(ov_mask)) >= 500:
                diff = np.median(ref_ov[ov_mask] - lab_v[ov_mask], axis=0)
                shift_L = float(np.clip(diff[0], -10.0, 10.0))
                shift_a = float(np.clip(diff[1], -5.0, 5.0))
                shift_b = float(np.clip(diff[2], -5.0, 5.0))
                lab_v[:, 0] = np.clip(lab_v[:, 0] + shift_L, 0.0, 100.0)
                lab_v[:, 1] = np.clip(lab_v[:, 1] + shift_a, -127.0, 127.0)
                lab_v[:, 2] = np.clip(lab_v[:, 2] + shift_b, -127.0, 127.0)
                vs["rgb"] = np.clip(cv2.cvtColor(lab_v[None, :, :], cv2.COLOR_LAB2RGB)[0], 0.0, 1.0)

    # First pass: compute weighted Lab mean + max ΔE disagreement across views
    acc_rgb = np.zeros((n_px, 3), dtype=np.float32)
    acc_w = np.zeros(n_px, dtype=np.float32)
    acc_cnt = np.zeros(n_px, dtype=np.uint8)
    best_lab = np.zeros((n_px, 3), dtype=np.float32)
    best_w = np.zeros(n_px, dtype=np.float32)
    max_de = np.zeros(n_px, dtype=np.float32)

    for vs in per_view_samples:
        pi = vs["px_idx"]
        wk = vs["weight"]
        lab_v = cv2.cvtColor(vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
        higher = wk > best_w[pi]
        hi_pi = pi[higher]
        best_w[hi_pi] = wk[higher]
        best_lab[hi_pi] = lab_v[higher]

    for vs in per_view_samples:
        pi = vs["px_idx"]
        lab_v = cv2.cvtColor(vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
        de = np.linalg.norm(lab_v - best_lab[pi], axis=1)
        max_de[pi] = np.maximum(max_de[pi], de)

    # Choose primary-reference-preserving dominant-view partitioning (NEVER average inconsistent facial features!)
    # or legacy smooth disagreement-sharpened weighted average.
    proj_mode = getattr(config, "projection_mode", "weighted_average")
    if proj_mode == "dominant_view":
        use_prim = bool(getattr(config, "primary_view_preservation", False))
        prim_name = str(getattr(config, "primary_view_name", "front"))
        prim_min_nd = float(getattr(config, "primary_ownership_min_ndotv", 0.28))
        prim_tw = max(0.02, float(getattr(config, "primary_transition_width", 0.14)))
        prim_rej_de = float(getattr(config, "primary_disagreement_reject_de", 14.0))
        seam_avoid = float(getattr(config, "seam_gradient_avoidance", 0.35))

        prim_conf_full = np.zeros(n_px, dtype=np.float32)
        prim_nd_full = np.zeros(n_px, dtype=np.float32)
        prim_lab_full = np.full((n_px, 3), np.nan, dtype=np.float32)
        if use_prim:
            prim_vs = next((v for v in per_view_samples if v["view_name"] == prim_name), None)
            if prim_vs is not None:
                ppi = prim_vs["px_idx"]
                pnd = prim_vs["ndotv"]
                t_own = np.clip((pnd - (prim_min_nd - prim_tw)) / prim_tw, 0.0, 1.0)
                base_own = t_own * t_own * (3.0 - 2.0 * t_own)
                # Slightly extend primary ownership across high-gradient landmarks (eyes/brows/lips/hairline)
                # so view seams land on smoother adjacent skin/hair rather than bisecting facial features!
                fg_boost = np.where(pnd >= max(0.12, prim_min_nd - prim_tw * 1.4), seam_avoid * prim_vs["feat_grad"], 0.0)
                p_conf = np.clip(base_own + fg_boost, 0.0, 1.0)
                # Never let snapped silhouette-border pixels lock out a clean secondary view!
                p_conf = np.where(prim_vs["use_snap"], 0.0, p_conf)
                p_conf = np.where(prim_vs["edge_w"] < 0.5, p_conf * 0.55, p_conf)
                prim_conf_full[ppi] = p_conf.astype(np.float32)
                prim_nd_full[ppi] = pnd
                prim_lab_full[ppi] = cv2.cvtColor(prim_vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]

        best_sc = np.full(n_px, -1.0, dtype=np.float32)
        best_lab_d = np.zeros((n_px, 3), dtype=np.float32)
        for vs in per_view_samples:
            pi = vs["px_idx"]
            sc = vs["score"].copy()
            if use_prim and vs["view_name"] == prim_name:
                sc = np.where(prim_conf_full[pi] > 0.0, np.maximum(sc, 0.5 + 2.0 * prim_conf_full[pi]), sc)
            elif use_prim:
                sc = sc * (1.0 - 0.85 * prim_conf_full[pi])
            lab_v = cv2.cvtColor(vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
            higher = sc > best_sc[pi]
            hi_pi = pi[higher]
            best_sc[hi_pi] = sc[higher]
            best_lab_d[hi_pi] = lab_v[higher]

        sec_ratio = float(getattr(config, "dominant_secondary_ratio", 0.72))
        max_sec_de = float(getattr(config, "max_secondary_de", 16.0))
        sharp = float(getattr(config, "dominant_sharpness", 12.0))
        disagree = np.zeros(n_px, dtype=bool)
        for vs in per_view_samples:
            pi = vs["px_idx"]
            sc = vs["score"].copy()
            is_prim_view = use_prim and (vs["view_name"] == prim_name)
            if is_prim_view:
                sc = np.where(prim_conf_full[pi] > 0.0, np.maximum(sc, 0.5 + 2.0 * prim_conf_full[pi]), sc)
            elif use_prim:
                sc = sc * (1.0 - 0.85 * prim_conf_full[pi])

            lab_v = cv2.cvtColor(vs["rgb"][None, :, :], cv2.COLOR_RGB2LAB)[0]
            de = np.linalg.norm(lab_v - best_lab_d[pi], axis=1)
            is_dom = sc >= best_sc[pi] * 0.9999
            band_t = np.clip((sc / np.maximum(best_sc[pi], 1e-6) - sec_ratio) / max(1e-4, 1.0 - sec_ratio), 0.0, 1.0)
            band_w = (band_t * band_t * (3.0 - 2.0 * band_t)).astype(np.float32)
            agree_w = (1.0 / (1.0 + np.exp(np.clip((de - max_sec_de) / 4.0, -10.0, 10.0)))).astype(np.float32)
            disagree[pi] |= (de > max_sec_de) & (band_w > 0.05)

            # Dominant ALWAYS keeps weight 1.0; secondary smoothly fades across transition band & ΔE agreement
            wk = np.where(
                is_dom,
                1.0,
                np.exp(np.clip(sharp * (sc - best_sc[pi]), -20.0, 0.0)) * band_w * agree_w,
            ).astype(np.float32)

            # Primary-reference disagreement rejection: if primary sees this texel cleanly AND
            # a secondary view disagrees sharply (e.g., side skin on front hair!), suppress secondary.
            if use_prim and not is_prim_view:
                p_here = prim_conf_full[pi]
                p_vis = (prim_nd_full[pi] >= 0.14) & np.isfinite(prim_lab_full[pi, 0])
                p_de = np.where(p_vis, np.linalg.norm(lab_v - np.nan_to_num(prim_lab_full[pi]), axis=1), 0.0)
                rej_w = np.where(
                    p_vis,
                    1.0 / (1.0 + np.exp(np.clip((p_de - prim_rej_de) / 3.0, -10.0, 10.0))),
                    1.0,
                ).astype(np.float32)
                wk = wk * (1.0 - p_here) * rej_w

            acc_rgb[pi] += vs["rgb"] * wk[:, None]
            acc_w[pi] += wk
            acc_cnt[pi] = np.minimum(255, acc_cnt[pi] + (wk > 0.08).astype(np.uint8))
    else:
        thresh = float(config.disagreement_de_threshold)
        disagree = max_de >= thresh
        alpha_full = 1.0 / (1.0 + np.exp(-np.clip((max_de - thresh) / 6.0, -10.0, 10.0))).astype(np.float32)
        for vs in per_view_samples:
            pi = vs["px_idx"]
            a_loc = alpha_full[pi]
            wk_raw = vs["weight"].copy()
            nd = np.clip(vs["ndotv"], 0.0, 1.0)
            ratio = np.power(np.maximum(nd, 1e-4), 3.0 * a_loc)
            is_best = wk_raw >= best_w[pi] * 0.99
            suppress = np.where(is_best, 1.0 + 1.5 * a_loc, 1.0 - 0.85 * a_loc)
            wk = wk_raw * (0.25 + 0.75 * ratio) * suppress
            acc_rgb[pi] += vs["rgb"] * wk[:, None]
            acc_w[pi] += wk
            acc_cnt[pi] = np.minimum(255, acc_cnt[pi] + (vs["weight"] > 0.02).astype(np.uint8))

    obs = acc_w > 1e-5
    blended = np.zeros((n_px, 3), dtype=np.float32)
    blended[obs] = np.clip(acc_rgb[obs] / acc_w[obs, None], 0.0, 1.0)

    rgb_out[ys, xs] = blended
    wsum_out[ys, xs] = acc_w
    obs_out[ys, xs] = obs
    cnt_out[ys, xs] = acc_cnt
    dis_out[ys, xs] = disagree & obs
    reg_info["_meta_excluded_behind_attachment_px"] = {"count": int(np.sum(excl_occ_out))}
    return rgb_out, wsum_out, obs_out, cnt_out, dis_out, reg_info


def project_multiview_references(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    island_mask: np.ndarray,
    config: ProjectionConfig,
    cameras_by_domain: dict[str, dict[str, Any]],
    *,
    bbox_diag: float,
) -> dict[str, Any]:
    """Run universal global + dedicated-component depth-buffered multi-view projection.

    Dedicated component views (e.g. fitted head above AssemblyGraph `cut_spec` plane) take
    precedence inside their `component_domain` with smooth Hermite collar feathering.
    """
    h, w = island_mask.shape
    global_specs = [v for v in config.views if v.priority == "global"]
    dedicated_groups: dict[str, list[ReferenceViewSpec]] = {}
    for v in config.views:
        if v.priority == "dedicated":
            dedicated_groups.setdefault(v.domain_id, []).append(v)

    all_reg: dict[str, dict[str, Any]] = {}

    # 1. Project global views
    g_cam = cameras_by_domain.get("global")
    if global_specs and g_cam is not None:
        g_rgb, g_w, g_obs, g_cnt, g_dis, g_reg = _project_domain_views(
            pos_ws, nrm_ws, island_mask, global_specs, g_cam, bbox_diag=bbox_diag, config=config
        )
        all_reg.update(g_reg)
    else:
        g_rgb = np.zeros((h, w, 3), dtype=np.float32)
        g_w = np.zeros((h, w), dtype=np.float32)
        g_obs = np.zeros((h, w), dtype=bool)
        g_cnt = np.zeros((h, w), dtype=np.uint8)
        g_dis = np.zeros((h, w), dtype=bool)

    out_rgb = g_rgb.copy()
    out_w = g_w.copy()
    out_obs = g_obs.copy()
    out_dis = g_dis.copy()
    # Provenance: 0=unresolved, 1=observed_dedicated, 2=observed_global, 3=blended_multiview
    provenance = np.zeros((h, w), dtype=np.uint8)
    provenance[g_obs & (g_cnt <= 1)] = 2
    provenance[g_obs & (g_cnt >= 2)] = 3

    # 2. Project dedicated component domains with precedence & collar feathering
    for dom_id, d_specs in dedicated_groups.items():
        d_cam = cameras_by_domain.get(dom_id)
        if d_cam is None:
            continue
        domain_obj = d_specs[0].component_domain
        dom_mask = _eval_domain_mask(pos_ws, island_mask, domain_obj)
        d_island = island_mask & (dom_mask > 0.01)
        if not d_island.any():
            continue
        d_rgb, d_w, d_obs, _d_cnt, d_dis, d_reg = _project_domain_views(
            pos_ws, nrm_ws, d_island, d_specs, d_cam, bbox_diag=bbox_diag, config=config
        )
        all_reg.update({k: v for k, v in d_reg.items() if not k.startswith("_meta_")})

        # Gentle Lab tone match ONLY inside the collar overlap so dedicated color fidelity stays primary
        collar = d_obs & g_obs & (dom_mask > 0.05) & (dom_mask < 0.95)
        if config.enable_color_balancing and int(np.sum(collar)) >= 200:
            lab_d = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2LAB)
            lab_g = cv2.cvtColor(g_rgb, cv2.COLOR_RGB2LAB)
            diff = np.median(lab_g[collar] - lab_d[collar], axis=0)
            lab_d[d_obs, 0] = np.clip(lab_d[d_obs, 0] + float(np.clip(diff[0], -8.0, 8.0)), 0.0, 100.0)
            lab_d[d_obs, 1] = np.clip(lab_d[d_obs, 1] + float(np.clip(diff[1], -4.0, 4.0)), -127.0, 127.0)
            lab_d[d_obs, 2] = np.clip(lab_d[d_obs, 2] + float(np.clip(diff[2], -4.0, 4.0)), -127.0, 127.0)
            d_rgb = np.clip(cv2.cvtColor(lab_d, cv2.COLOR_LAB2RGB), 0.0, 1.0)

        # Smooth precedence blend: inside domain core (dom_mask ≈ 1), dedicated replaces global!
        blend_a = np.where(d_obs, np.where(g_obs, dom_mask, 1.0), 0.0).astype(np.float32)
        out_rgb = out_rgb * (1.0 - blend_a[:, :, None]) + d_rgb * blend_a[:, :, None]
        out_w = np.maximum(out_w, d_w * blend_a)
        out_obs = out_obs | d_obs
        out_dis = out_dis | (d_dis & (blend_a > 0.4))
        provenance[d_obs & (blend_a >= 0.35)] = 1

    # Normalized confidence in [0, 1]
    confidence = np.clip(out_w / 1.15, 0.0, 1.0).astype(np.float32)
    confidence[~out_obs] = 0.0

    per_view_cov: dict[str, float] = {}
    for k_reg, v_reg in all_reg.items():
        if k_reg.startswith("_meta_"):
            continue
        vname_short = k_reg.split(":", 1)[-1]
        cov_val = float(v_reg.get("uv_coverage_pct", 0.0))
        per_view_cov[vname_short] = max(per_view_cov.get(vname_short, 0.0), cov_val)

    return {
        "albedo_f32": np.clip(out_rgb, 0.0, 1.0),
        "observed_mask": out_obs,
        "provenance": provenance,
        "confidence": confidence,
        "disagree_mask": out_dis,
        "registration": all_reg,
        "per_view_coverage_pct": per_view_cov,
    }
