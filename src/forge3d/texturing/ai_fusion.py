"""Universal R2-A AI texturing fusion utilities (zero asset-specific hardcoding).

Provides:
  - V2 intrinsic albedo fusion (removes low-frequency cast shadows while preserving high-frequency
    surface details, chroma identity, and markings)
  - V2 depth-buffered multi-view scalar PBR projection (Marigold-IID Appearance roughness & metallic)
    with confidence-gated blending against R1 stylized material zone estimates
  - V3 exact pixel-aligned MV-Adapter multi-view projection onto UV space (zero nvdiffrast/cvcuda)
  - V4 confidence-aware hybrid compositor combining high-confidence reference-derived texels with
    Lab color-matched AI-generated fill + explicit provenance map (0..6)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from forge3d.texturing.projection import load_raw_f32_buffer

# Explicit V4 hybrid provenance codes & distinct diagnostic palette
V4_PROVENANCE_LABELS: dict[int, str] = {
    0: "unresolved",
    1: "original_observed_dedicated",
    2: "original_observed_global",
    3: "ai_corrected_reference",
    4: "ai_generated",
    5: "hybrid_blended",
    6: "procedural_fill",
}

V4_PROVENANCE_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (24, 24, 28),      # unresolved (near-black)
    1: (46, 204, 113),    # original_observed_dedicated (emerald)
    2: (52, 152, 219),    # original_observed_global (sky blue)
    3: (32, 201, 185),    # ai_corrected_reference (cyan-teal)
    4: (230, 126, 34),    # ai_generated (orange)
    5: (241, 196, 15),    # hybrid_blended (gold)
    6: (155, 89, 182),    # procedural_fill (purple)
}


def fuse_intrinsic_albedo(
    orig_rgb_u8: np.ndarray,
    marigold_albedo_u8: np.ndarray,
    fg_mask: np.ndarray,
    *,
    chroma_preserve: float = 0.80,
    detail_preserve: float = 0.65,
    luma_anchor_strength: float = 0.45,
    hf_sigma: float = 3.2,
) -> np.ndarray:
    """Fuse Marigold-IID Lighting albedo with original reference image in CIE Lab.

    Removes low-frequency directional shadows & lighting falloff while retaining:
      - High-frequency surface micro-detail (scales, iris edges, stitching, grain)
      - Original chromatic hue/saturation (preventing diffusion desaturation/hue drift)
      - Anchored foreground median luminance (preventing washed-out flattening)
    """
    orig_f = np.clip(orig_rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    if marigold_albedo_u8.shape[:2] != orig_rgb_u8.shape[:2]:
        mg_u8 = cv2.resize(marigold_albedo_u8, (orig_rgb_u8.shape[1], orig_rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        mg_u8 = marigold_albedo_u8
    mg_f = np.clip(mg_u8.astype(np.float32) / 255.0, 0.0, 1.0)

    lab_orig = cv2.cvtColor(orig_f, cv2.COLOR_RGB2LAB)
    lab_mg = cv2.cvtColor(mg_f, cv2.COLOR_RGB2LAB)

    L_orig = lab_orig[:, :, 0]
    L_mg = lab_mg[:, :, 0]

    # Anchor Marigold global lightness median to original so exposure doesn't jump wildly
    if fg_mask.any():
        med_o = float(np.median(L_orig[fg_mask]))
        med_m = float(np.median(L_mg[fg_mask]))
        shift = (med_o - med_m) * float(np.clip(luma_anchor_strength, 0.0, 1.0))
        L_mg_adj = np.clip(L_mg + shift, 0.0, 100.0)
    else:
        L_mg_adj = L_mg

    # High-frequency detail band from original keeps crisp eyes, scales, buckles & markings
    L_orig_low = cv2.GaussianBlur(L_orig, (0, 0), sigmaX=hf_sigma, sigmaY=hf_sigma)
    L_mg_low = cv2.GaussianBlur(L_mg_adj, (0, 0), sigmaX=hf_sigma, sigmaY=hf_sigma)
    hf_orig = L_orig - L_orig_low
    hf_mg = L_mg_adj - L_mg_low

    dp = float(np.clip(detail_preserve, 0.0, 1.0))
    L_out = np.clip(L_mg_low + dp * hf_orig + (1.0 - dp) * hf_mg, 0.0, 100.0)

    # Protect vivid bright accents (e.g., glossy eyes, gemstones, painted emblems) that intrinsic
    # lighting models sometimes misclassify as specular residual and crush to black.
    hsv_orig = cv2.cvtColor(orig_f, cv2.COLOR_RGB2HSV)
    sat_orig = hsv_orig[:, :, 1]
    crushed = np.clip((L_orig - L_mg - 8.0) / 22.0, 0.0, 1.0)
    vivid = np.clip((sat_orig - 0.45) / 0.30, 0.0, 1.0)
    accent_protect = np.clip(crushed * vivid, 0.0, 1.0) * fg_mask.astype(np.float32)
    if np.any(accent_protect > 0.01):
        accent_protect = cv2.GaussianBlur(accent_protect, (0, 0), sigmaX=1.0, sigmaY=1.0)
        L_out = np.clip(accent_protect * L_orig + (1.0 - accent_protect) * L_out, 0.0, 100.0)

    cp = float(np.clip(chroma_preserve, 0.0, 1.0))
    a_out = cp * lab_orig[:, :, 1] + (1.0 - cp) * lab_mg[:, :, 1]
    b_out = cp * lab_orig[:, :, 2] + (1.0 - cp) * lab_mg[:, :, 2]

    lab_out = np.stack([L_out, a_out, b_out], axis=2).astype(np.float32)
    rgb_out = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    # Leave non-foreground pixels untouched
    out_f = np.where(fg_mask[:, :, None], rgb_out, orig_f)
    return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)


def calibrate_marigold_scalar_map(
    raw_f32: np.ndarray,
    fg_mask: np.ndarray,
    *,
    kind: str,
) -> np.ndarray:
    """Remap compressed Marigold-IID Appearance scalar predictions to physical PBR [0, 1].

    Marigold-IID Appearance encodes roughness/metallicity inside a compressed offset band
    (e.g. non-metals around 0.33-0.42, metals peaking 0.52-0.75). Using the raw image's own
    background/dielectric baseline cleanly eliminates false global semi-metallic sheen.
    """
    arr = np.clip(raw_f32.astype(np.float32), 0.0, 1.0)
    if not fg_mask.any():
        return arr
    if kind == "metallic":
        # Dielectric floor: median of background + lower foreground bulk
        bg_mask = ~fg_mask
        if int(np.sum(bg_mask)) > 100:
            bg_ref = float(np.median(arr[bg_mask]))
        else:
            bg_ref = float(np.percentile(arr[fg_mask], 35))
        fg_p35 = float(np.percentile(arr[fg_mask], 35))
        lo = max(bg_ref, fg_p35) + 0.08
        hi = max(lo + 0.16, float(np.percentile(arr[fg_mask], 99.5)))
        out = np.clip((arr - lo) / max(1e-4, hi - lo), 0.0, 1.0)
        # Soft-threshold minor noise so dielectrics remain pure 0.0
        return np.where(out < 0.15, 0.0, out).astype(np.float32)
    if kind == "roughness":
        med = float(np.median(arr[fg_mask]))
        lo = max(0.0, med - 0.16)
        hi = min(1.0, med + 0.12)
        out = np.clip((arr - lo) / max(1e-4, hi - lo), 0.0, 1.0)
        return np.clip(0.22 + out * 0.66, 0.05, 0.98).astype(np.float32)
    return arr


def _eval_plane_mask_ws(pos_ws: np.ndarray, valid_mask: np.ndarray, domain: dict[str, Any] | None) -> np.ndarray:
    if not domain:
        return valid_mask.astype(np.float32)
    out = np.zeros(valid_mask.shape, dtype=np.float32)
    if not valid_mask.any():
        return out
    pts = pos_ws[valid_mask]
    orig = np.asarray(domain["origin"], dtype=np.float32)
    nrm = np.asarray(domain["normal"], dtype=np.float32)
    nrm = nrm / max(1e-8, float(np.linalg.norm(nrm)))
    sign = 1.0 if domain.get("keep_side", "positive") == "positive" else -1.0
    cw = max(1e-5, float(domain.get("collar_width", 0.04)))
    sd = np.dot(pts - orig[None, :], nrm) * sign
    t = np.clip((sd + 0.5 * cw) / cw, 0.0, 1.0)
    out[valid_mask] = t * t * (3.0 - 2.0 * t)
    for box in domain.get("exclude_aabbs") or []:
        bmin = box.get("min") or box.get("bounds_min")
        bmax = box.get("max") or box.get("bounds_max")
        if bmin and bmax:
            in_ex = (
                (pos_ws[:, :, 0] >= bmin[0]) & (pos_ws[:, :, 0] <= bmax[0])
                & (pos_ws[:, :, 1] >= bmin[1]) & (pos_ws[:, :, 1] <= bmax[1])
                & (pos_ws[:, :, 2] >= bmin[2]) & (pos_ws[:, :, 2] <= bmax[2])
            )
            out[in_ex] = 0.0
    return out


def project_scalar_pbr_maps(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    island_mask: np.ndarray,
    view_entries: list[dict[str, Any]],
    cameras_by_domain: dict[str, dict[str, Any]],
    *,
    bbox_diag: float,
    depth_tolerance_ratio: float = 0.012,
    min_ndotv: float = 0.16,
    angle_power: float = 3.2,
    erode_px: int = 3,
) -> dict[str, np.ndarray]:
    """Project per-view scalar roughness & metallic PNGs onto UV space via exact float32 depth buffers.

    Each item in `view_entries` has:
      - `domain_id`: str ("global" or "head")
      - `view_name`: str ("front", "back", "left", "right")
      - `roughness_path`: str
      - `metallic_path`: str
      - `ref_mask_path`: str (original RGBA reference cutout for silhouette registration)
      - `reg`: dict from registration (scale_x, scale_y, offset_x, offset_y, ref_center_xy, sil_center_xy)
      - `weight_multiplier`: float
      - `domain_spec`: optional plane dict
    """
    h, w = island_mask.shape
    ys, xs = np.nonzero(island_mask)
    rough_num = np.zeros(len(ys), dtype=np.float32)
    metal_num = np.zeros(len(ys), dtype=np.float32)
    w_den = np.zeros(len(ys), dtype=np.float32)
    if len(ys) == 0 or not view_entries:
        return {
            "roughness_f32": np.zeros((h, w), dtype=np.float32),
            "metallic_f32": np.zeros((h, w), dtype=np.float32),
            "weight_f32": np.zeros((h, w), dtype=np.float32),
            "observed_mask": np.zeros((h, w), dtype=bool),
        }

    pts = pos_ws[ys, xs]
    nms = nrm_ws[ys, xs]
    n_len = np.linalg.norm(nms, axis=1, keepdims=True)
    nms_u = np.where(n_len > 1e-6, nms / np.maximum(n_len, 1e-6), 0.0)
    valid_n = (n_len[:, 0] > 0.5) & np.all(np.isfinite(pts), axis=1)

    for ve in view_entries:
        dom_id = ve["domain_id"]
        vname = ve["view_name"]
        cam_dom = cameras_by_domain.get(dom_id) or {}
        cam = (cam_dom.get("cameras") or {}).get(vname)
        reg = ve.get("reg")
        if cam is None or reg is None:
            continue

        res = int(cam["resolution"])
        ortho_scale = float(cam["ortho_scale"])
        mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
        view_dir = np.asarray(cam["view_dir_ws"], dtype=np.float32)
        view_dir = view_dir / max(1e-8, float(np.linalg.norm(view_dir)))

        dom_bmin = cam_dom.get("bbox_min")
        dom_bmax = cam_dom.get("bbox_max")
        if isinstance(dom_bmin, list) and isinstance(dom_bmax, list) and len(dom_bmin) == 3:
            dom_diag = float(np.linalg.norm(np.asarray(dom_bmax) - np.asarray(dom_bmin)))
            eff_diag = min(float(bbox_diag), max(1e-4, dom_diag))
        else:
            eff_diag = max(1e-4, float(bbox_diag))
        depth_tol = float(depth_tolerance_ratio) * eff_diag

        depth_rgba = load_raw_f32_buffer(cam["depth_f32_path"], res, res, flip_y=True)
        z_buf = depth_rgba[:, :, 0]
        hit_buf = depth_rgba[:, :, 3] > 0.5

        with Image.open(ve["roughness_path"]) as rim:
            r_map = np.asarray(rim.convert("L"), dtype=np.float32) / 255.0
        with Image.open(ve["metallic_path"]) as mim:
            m_map = np.asarray(mim.convert("L"), dtype=np.float32) / 255.0
        with Image.open(ve["ref_mask_path"]) as aim:
            alpha = np.asarray(aim.convert("RGBA"))[:, :, 3] > 128
        if erode_px > 0:
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
            alpha = cv2.erode(alpha.astype(np.uint8), ker, iterations=1) > 0

        rh, rw = r_map.shape[:2]
        p_cam = pts @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        sx = (p_cam[:, 0] / ortho_scale + 0.5) * (res - 1)
        sy = (0.5 - p_cam[:, 1] / ortho_scale) * (res - 1)
        z_view = -p_cam[:, 2]
        sxi = np.round(sx).astype(np.int32)
        syi = np.round(sy).astype(np.int32)
        in_cam = (sxi >= 0) & (sxi < res) & (syi >= 0) & (syi < res)
        ndotv = np.sum(nms_u * view_dir[None, :], axis=1)
        vis = valid_n & in_cam & (ndotv >= float(min_ndotv))
        vi = np.nonzero(vis)[0]
        if len(vi) == 0:
            continue

        x_v, y_v = sxi[vi], syi[vi]
        ok_d = hit_buf[y_v, x_v] & ((z_view[vi] - z_buf[y_v, x_v]) <= depth_tol)
        cand = vi[ok_d]
        if len(cand) == 0:
            continue

        # Map rendered ortho pixel -> registered reference pixel
        if "ref_center_xy" in reg and "sil_center_xy" in reg:
            rcx, rcy = float(reg["ref_center_xy"][0]), float(reg["ref_center_xy"][1])
            scx, scy = float(reg["sil_center_xy"][0]), float(reg["sil_center_xy"][1])
        else:
            # Derive exact bbox centers matching register_reference_to_render_silhouette()
            with Image.open(ve["ref_mask_path"]) as r_im:
                r_raw_fg = np.asarray(r_im.convert("RGBA"))[:, :, 3] >= 128
            ry_f, rx_f = np.nonzero(r_raw_fg)
            rcx = 0.5 * (float(rx_f.min()) + float(rx_f.max())) if len(rx_f) else 0.5 * (rw - 1)
            rcy = 0.5 * (float(ry_f.min()) + float(ry_f.max())) if len(ry_f) else 0.5 * (rh - 1)
            with Image.open(cam["silhouette_png_path"]) as s_im:
                s_raw = np.asarray(s_im.convert("RGB"))[:, :, 0] > 127
            sy_f, sx_f = np.nonzero(s_raw)
            scx = 0.5 * (float(sx_f.min()) + float(sx_f.max())) if len(sx_f) else 0.5 * (res - 1)
            scy = 0.5 * (float(sy_f.min()) + float(sy_f.max())) if len(sy_f) else 0.5 * (res - 1)
        rx = rcx + (sx[cand] - scx) / max(1e-5, float(reg["scale_x"])) - float(reg["offset_x"])
        ry = rcy + (sy[cand] - scy) / max(1e-5, float(reg["scale_y"])) - float(reg["offset_y"])
        in_b = (rx >= 0) & (rx <= rw - 1) & (ry >= 0) & (ry <= rh - 1)
        cand = cand[in_b]
        rx, ry = rx[in_b], ry[in_b]
        if len(cand) == 0:
            continue
        rxi = np.clip(np.round(rx).astype(np.int32), 0, rw - 1)
        ryi = np.clip(np.round(ry).astype(np.int32), 0, rh - 1)
        fg_ok = alpha[ryi, rxi]
        cand = cand[fg_ok]
        rxi, ryi = rxi[fg_ok], ryi[fg_ok]
        if len(cand) == 0:
            continue

        wt = np.power(np.clip(ndotv[cand], 0.0, 1.0), float(angle_power)) * float(ve.get("weight_multiplier", 1.0))
        if ve.get("domain_spec"):
            d_mask = _eval_plane_mask_ws(pos_ws, island_mask, ve["domain_spec"])
            wt = wt * d_mask[ys[cand], xs[cand]]

        rough_num[cand] += r_map[ryi, rxi] * wt
        metal_num[cand] += m_map[ryi, rxi] * wt
        w_den[cand] += wt

    r_out = np.zeros((h, w), dtype=np.float32)
    m_out = np.zeros((h, w), dtype=np.float32)
    w_out = np.zeros((h, w), dtype=np.float32)
    obs = np.zeros((h, w), dtype=bool)
    ok = w_den > 1e-5
    if ok.any():
        r_out[ys[ok], xs[ok]] = np.clip(rough_num[ok] / w_den[ok], 0.0, 1.0)
        m_out[ys[ok], xs[ok]] = np.clip(metal_num[ok] / w_den[ok], 0.0, 1.0)
        w_out[ys[ok], xs[ok]] = w_den[ok]
        obs[ys[ok], xs[ok]] = True
    return {
        "roughness_f32": r_out,
        "metallic_f32": m_out,
        "weight_f32": w_out,
        "observed_mask": obs,
    }


def project_mvadapter_views_to_uv(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    island_mask: np.ndarray,
    mv_view_paths: dict[str, str],
    mv_cameras_data: dict[str, Any],
    *,
    bbox_diag: float,
    depth_tolerance_ratio: float = 0.015,
    min_ndotv: float = 0.14,
    angle_power: float = 3.8,
    sil_erode_px: int = 2,
    enable_color_balance: bool = True,
    suppress_white_bg_hallucination: bool = True,
    ref_fg_luma_p90: float | None = None,
) -> dict[str, Any]:
    """Project pixel-aligned 6-view MV-Adapter RGB renders directly onto UV space.

    Uses exact Blender orthographic matrices (zero warping, zero nvdiffrast/cvcuda!),
    erodes silhouette_<v>.png strictly so neutral-gray 0.5 backgrounds never bleed onto rims,
    and optionally suppresses flat blown-white interior hallucinations when the input
    reference foreground is not itself predominantly white.
    """
    h, w = island_mask.shape
    ys, xs = np.nonzero(island_mask)
    n_px = len(ys)
    rgb_num = np.zeros((n_px, 3), dtype=np.float32)
    w_sum = np.zeros(n_px, dtype=np.float32)
    best_w = np.zeros(n_px, dtype=np.float32)
    obs_flat = np.zeros(n_px, dtype=bool)
    cams = mv_cameras_data.get("cameras") or {}
    if n_px == 0 or not mv_view_paths:
        return {
            "albedo_f32": np.zeros((h, w, 3), dtype=np.float32),
            "observed_mask": np.zeros((h, w), dtype=bool),
            "confidence": np.zeros((h, w), dtype=np.float32),
            "observed_pct": 0.0,
            "suppressed_white_pct": 0.0,
        }

    check_white = bool(suppress_white_bg_hallucination) and (ref_fg_luma_p90 is None or float(ref_fg_luma_p90) < 0.88)
    suppressed_white_px = 0
    total_cand_px = 0

    pts = pos_ws[ys, xs]
    nms = nrm_ws[ys, xs]
    n_len = np.linalg.norm(nms, axis=1, keepdims=True)
    nms_u = np.where(n_len > 1e-6, nms / np.maximum(n_len, 1e-6), 0.0)
    valid_n = (n_len[:, 0] > 0.5) & np.all(np.isfinite(pts), axis=1)
    depth_tol = float(depth_tolerance_ratio) * max(1e-4, float(bbox_diag))

    # Optional Lab anchoring to front MV-Adapter view for seamless view-to-view exposure
    front_lab_ref: tuple[np.ndarray, np.ndarray] | None = None
    view_order = ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]
    ordered_views = [v for v in view_order if v in mv_view_paths and v in cams] + [
        v for v in mv_view_paths if v not in view_order and v in cams
    ]

    for vn in ordered_views:
        cam = cams[vn]
        res = int(cam["resolution"])
        ortho_scale = float(cam["ortho_scale"])
        mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
        view_dir = np.asarray(cam["view_dir_ws"], dtype=np.float32)
        view_dir = view_dir / max(1e-8, float(np.linalg.norm(view_dir)))

        depth_rgba = load_raw_f32_buffer(cam["depth_f32_path"], res, res, flip_y=True)
        z_buf = depth_rgba[:, :, 0]
        hit_buf = depth_rgba[:, :, 3] > 0.5

        with Image.open(cam["silhouette_png_path"]) as sim:
            sil_mask = np.asarray(sim.convert("RGB"))[:, :, 0] > 127
        if sil_erode_px > 0:
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sil_erode_px + 1, 2 * sil_erode_px + 1))
            sil_er = cv2.erode(sil_mask.astype(np.uint8), ker, iterations=1) > 0
        else:
            sil_er = sil_mask

        with Image.open(mv_view_paths[vn]) as vim:
            img_rgb = np.asarray(vim.convert("RGB").resize((res, res), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        # Detect flat blown-white interior hallucinations before projection & Lab anchoring
        white_halluc = np.zeros((res, res), dtype=bool)
        if check_white:
            luma_v = 0.2126 * img_rgb[:, :, 0] + 0.7152 * img_rgb[:, :, 1] + 0.0722 * img_rgb[:, :, 2]
            loc_m = cv2.blur(luma_v, (7, 7))
            loc_sq = cv2.blur(luma_v * luma_v, (7, 7))
            loc_std = np.sqrt(np.maximum(loc_sq - loc_m * loc_m, 0.0))
            min_rgb = np.min(img_rgb, axis=2)
            white_halluc = (min_rgb > 0.92) & (loc_std < 0.025)
            # Dilate slightly so anti-aliased gray/white fringes around hallucinated holes don't leak
            if white_halluc.any():
                white_halluc = cv2.dilate(white_halluc.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0

        # Subtle bounded Lab exposure anchor against front view across clean foreground
        clean_sil = sil_er & (~white_halluc)
        if enable_color_balance and clean_sil.any():
            lab_v = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
            if front_lab_ref is None:
                front_lab_ref = (
                    np.median(lab_v[clean_sil], axis=0),
                    np.maximum(np.std(lab_v[clean_sil], axis=0), 1e-3),
                )
            elif vn in ("left", "right", "back"):
                ref_m, _ = front_lab_ref
                cur_m = np.median(lab_v[clean_sil], axis=0)
                shift = np.clip((ref_m - cur_m) * 0.25, -4.5, 4.5)
                lab_v[:, :, 0] = np.clip(lab_v[:, :, 0] + shift[0], 0.0, 100.0)
                img_rgb = np.clip(cv2.cvtColor(lab_v, cv2.COLOR_LAB2RGB), 0.0, 1.0)

        p_cam = pts @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        sx = (p_cam[:, 0] / ortho_scale + 0.5) * (res - 1)
        sy = (0.5 - p_cam[:, 1] / ortho_scale) * (res - 1)
        z_view = -p_cam[:, 2]
        sxi = np.clip(np.round(sx).astype(np.int32), 0, res - 1)
        syi = np.clip(np.round(sy).astype(np.int32), 0, res - 1)
        in_cam = (sx >= 0.0) & (sx <= res - 1.0) & (sy >= 0.0) & (sy <= res - 1.0)
        ndotv = np.sum(nms_u * view_dir[None, :], axis=1)
        vis = valid_n & in_cam & (ndotv >= float(min_ndotv))
        vi = np.nonzero(vis)[0]
        if len(vi) == 0:
            continue

        x_v, y_v = sxi[vi], syi[vi]
        ok_d = hit_buf[y_v, x_v] & sil_er[y_v, x_v] & ((z_view[vi] - z_buf[y_v, x_v]) <= depth_tol)
        cand_raw = vi[ok_d]
        if len(cand_raw) == 0:
            continue
        total_cand_px += len(cand_raw)
        if check_white:
            bad_w = white_halluc[syi[cand_raw], sxi[cand_raw]]
            suppressed_white_px += int(np.sum(bad_w))
            cand = cand_raw[~bad_w]
            if len(cand) == 0:
                continue
        else:
            cand = cand_raw

        # Bilinear sample from generated view
        rx, ry = sx[cand], sy[cand]
        x0 = np.clip(np.floor(rx).astype(np.int32), 0, res - 1)
        y0 = np.clip(np.floor(ry).astype(np.int32), 0, res - 1)
        x1 = np.clip(x0 + 1, 0, res - 1)
        y1 = np.clip(y0 + 1, 0, res - 1)
        fx = np.clip(rx - x0, 0.0, 1.0)[:, None]
        fy = np.clip(ry - y0, 0.0, 1.0)[:, None]
        samp = (
            (img_rgb[y0, x0] * (1.0 - fx) + img_rgb[y0, x1] * fx) * (1.0 - fy)
            + (img_rgb[y1, x0] * (1.0 - fx) + img_rgb[y1, x1] * fx) * fy
        )

        # Balanced cardinal preference prevents polar smearing on vertical walls while covering top/bottom
        polar_mult = 0.65 if "top" in vn or "bottom" in vn else 1.0
        ang_w = np.power(np.clip(ndotv[cand], 0.0, 1.0), float(angle_power)) * polar_mult

        rgb_num[cand] += samp * ang_w[:, None]
        w_sum[cand] += ang_w
        best_w[cand] = np.maximum(best_w[cand], np.clip(ndotv[cand], 0.0, 1.0) * polar_mult)
        obs_flat[cand] = True

    albedo_out = np.zeros((h, w, 3), dtype=np.float32)
    obs_out = np.zeros((h, w), dtype=bool)
    conf_out = np.zeros((h, w), dtype=np.float32)
    ok = obs_flat & (w_sum > 1e-6)
    if ok.any():
        albedo_out[ys[ok], xs[ok]] = np.clip(rgb_num[ok] / w_sum[ok, None], 0.0, 1.0)
        obs_out[ys[ok], xs[ok]] = True
        conf_out[ys[ok], xs[ok]] = np.clip(best_w[ok], 0.0, 1.0)

    return {
        "albedo_f32": albedo_out,
        "observed_mask": obs_out,
        "confidence": conf_out,
        "observed_pct": round(100.0 * float(np.sum(obs_out)) / max(1, int(np.sum(island_mask))), 2),
        "suppressed_white_pct": round(100.0 * float(suppressed_white_px) / max(1, total_cand_px), 2),
    }


def composite_hybrid_v4(
    v2_albedo_f32: np.ndarray,
    v2_conf: np.ndarray,
    v2_prov: np.ndarray,
    v2_disagree: np.ndarray,
    v3_albedo_f32: np.ndarray,
    v3_obs_mask: np.ndarray,
    island_mask: np.ndarray,
    *,
    high_conf_thresh: float = 0.42,
    low_conf_thresh: float = 0.14,
    feather_sigma: float = 2.0,
) -> dict[str, Any]:
    """Composite high-confidence V2 reference texels with color-matched V3 AI-generated fill.

    Emits explicit provenance codes matching `V4_PROVENANCE_LABELS`:
      0=unresolved, 1=original_observed_dedicated, 2=original_observed_global,
      3=ai_corrected_reference, 4=ai_generated, 5=hybrid_blended, 6=procedural_fill
    """
    h, w = island_mask.shape
    v2 = np.clip(v2_albedo_f32.astype(np.float32), 0.0, 1.0)
    v3 = np.clip(v3_albedo_f32.astype(np.float32), 0.0, 1.0)
    v2_obs = island_mask & (v2_prov >= 1) & (v2_prov <= 3)
    v3_obs = island_mask & v3_obs_mask

    # Global bounded Lab color transfer aligning V3's palette/exposure to V2 over reliable overlap
    overlap = v2_obs & v3_obs & (v2_conf >= high_conf_thresh) & (~v2_disagree)
    v3_matched = v3.copy()
    if int(np.sum(overlap)) >= 500:
        lab_v2 = cv2.cvtColor(v2, cv2.COLOR_RGB2LAB)
        lab_v3 = cv2.cvtColor(v3, cv2.COLOR_RGB2LAB)
        m2 = np.mean(lab_v2[overlap], axis=0)
        s2 = np.maximum(np.std(lab_v2[overlap], axis=0), 1e-3)
        m3 = np.mean(lab_v3[overlap], axis=0)
        s3 = np.maximum(np.std(lab_v3[overlap], axis=0), 1e-3)
        gain = np.clip(s2 / s3, 0.72, 1.35)
        shift = np.clip(m2 - m3, -14.0, 14.0)
        for ch in range(3):
            centered = lab_v3[:, :, ch] - m3[ch]
            if ch == 0:
                lab_v3[:, :, ch] = np.clip(m3[ch] + centered * gain[ch] + shift[ch] * 0.85, 0.0, 100.0)
            else:
                lab_v3[:, :, ch] = np.clip(m3[ch] + centered * (0.5 + 0.5 * gain[ch]) + shift[ch] * 0.75, -127.0, 127.0)
        v3_matched = np.clip(cv2.cvtColor(lab_v3, cv2.COLOR_LAB2RGB), 0.0, 1.0)

    # Smooth trust mask T_v2:
    # - 1.0 on high-confidence agreeing V2 reference texels
    # - drops toward 0.0 on unseen, low-confidence, grazing, or strongly disagreeing texels
    span = max(1e-4, float(high_conf_thresh) - float(low_conf_thresh))
    trust = np.clip((v2_conf - float(low_conf_thresh)) / span, 0.0, 1.0)
    trust = np.where(v2_obs, trust, 0.0)
    # Disagreeing multi-view regions defer partially to consistent V3 geometry-guided views
    trust = np.where(v2_disagree & v3_obs, trust * 0.25, trust)
    # Preserve V2 completely wherever V3 did not observe anything
    trust = np.where(v2_obs & (~v3_obs), 1.0, trust)
    if feather_sigma > 0.0 and island_mask.any():
        mf = island_mask.astype(np.float32)
        den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma), 1e-4)
        trust = cv2.GaussianBlur(trust * mf, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma) / den
        trust = np.where(v2_obs & (~v3_obs), 1.0, trust)
        trust = np.where((~v2_obs) & v3_obs, 0.0, trust)
        trust = np.clip(trust, 0.0, 1.0)

    # Composite V2 + V3_matched
    has_any = v2_obs | v3_obs
    out_alb = np.where(
        has_any[:, :, None],
        trust[:, :, None] * v2 + (1.0 - trust[:, :, None]) * v3_matched,
        v2,
    )
    out_alb = np.clip(out_alb, 0.0, 1.0).astype(np.float32)

    # Explicit V4 provenance map
    prov_v4 = np.zeros((h, w), dtype=np.uint8)
    prov_v4[island_mask & (~has_any)] = 6  # fell back to procedural/pull-push fill from V2
    prov_v4[v2_obs & (trust >= 0.85)] = 3  # ai_corrected_reference (Marigold-IID + original)
    # Distinguish dedicated vs global high-confidence cores for fine provenance reporting
    prov_v4[v2_obs & (v2_prov == 1) & (trust >= 0.92)] = 1
    prov_v4[v2_obs & (v2_prov == 2) & (trust >= 0.92)] = 2
    prov_v4[v3_obs & (trust <= 0.15)] = 4  # ai_generated (MV-Adapter)
    prov_v4[has_any & (trust > 0.15) & (trust < 0.85)] = 5  # hybrid_blended

    prov_viz = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)
    for code, rgb in V4_PROVENANCE_COLORS_RGB.items():
        prov_viz[island_mask & (prov_v4 == code)] = rgb

    n_isl = max(1, int(np.sum(island_mask)))
    shares = {
        V4_PROVENANCE_LABELS[c]: round(100.0 * float(np.sum(island_mask & (prov_v4 == c))) / n_isl, 2)
        for c in range(7)
    }

    return {
        "albedo_f32": out_alb,
        "provenance_v4": prov_v4,
        "provenance_viz_rgb": prov_viz,
        "trust_v2": trust.astype(np.float32),
        "coverage_shares_pct": shares,
    }
