"""Deterministic Tier-A delighting for reference views and projected UV-space albedo.

Removes localized clipped specular glare on reference artwork (preserving bright genuine pigments)
and applies bounded AO crevice lift + per-zone low-frequency directional shading flattening.
"""

from __future__ import annotations

import cv2
import numpy as np


def delight_reference_image(
    rgb_u8: np.ndarray,
    fg_mask: np.ndarray,
    *,
    specular_strength: float = 0.55,
) -> np.ndarray:
    """Attenuate localized specular glare highlights while preserving genuine bright pigments.

    A pixel is considered a specular hotspot ONLY when it is simultaneously:
      1. Significantly brighter in Lab L* than its local bilateral neighborhood (small localized bump), AND
      2. Desaturated relative to its local neighborhood (white/neutral light reflection), AND
      3. Sitting on a foreground region that actually has pigment nearby (not uniform cream/ivory/white).
    """
    if specular_strength <= 0.0 or not fg_mask.any():
        return rgb_u8.copy()

    rgb_f = rgb_u8.astype(np.float32) / 255.0
    # Convert RGB -> OpenCV Lab (float32: L in [0,100], a/b in [-127,127])
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)

    # Local reference via Gaussian blur masked to foreground so background never pulls local L
    fg_f = fg_mask.astype(np.float32)
    denom = cv2.GaussianBlur(fg_f, (0, 0), sigmaX=12.0, sigmaY=12.0)
    denom_safe = np.maximum(denom, 1e-4)
    local_L = cv2.GaussianBlur(L * fg_f, (0, 0), sigmaX=12.0, sigmaY=12.0) / denom_safe
    local_c = cv2.GaussianBlur(chroma * fg_f, (0, 0), sigmaX=12.0, sigmaY=12.0) / denom_safe

    # Hotspots: local L spike > +12 AND local chroma drop on colored surfaces (local_c > 8)
    dL = L - local_L
    dc = local_c - chroma
    is_pigmented = local_c > 8.0
    spike_w = np.clip((dL - 10.0) / 24.0, 0.0, 1.0)
    desat_w = np.clip((dc + 2.0) / 14.0, 0.0, 1.0)
    glare_w = np.where(fg_mask & is_pigmented, spike_w * desat_w, 0.0)
    glare_w = cv2.GaussianBlur(glare_w.astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0)
    glare_w = np.clip(glare_w * float(specular_strength), 0.0, 0.80)

    # Pull hotspot L & chroma smoothly toward local neighborhood
    local_a = cv2.GaussianBlur(lab[:, :, 1] * fg_f, (0, 0), sigmaX=12.0, sigmaY=12.0) / denom_safe
    local_b = cv2.GaussianBlur(lab[:, :, 2] * fg_f, (0, 0), sigmaX=12.0, sigmaY=12.0) / denom_safe

    lab_out = lab.copy()
    lab_out[:, :, 0] = L * (1.0 - glare_w) + np.minimum(L, local_L + 4.0) * glare_w
    lab_out[:, :, 1] = lab[:, :, 1] * (1.0 - glare_w * 0.65) + local_a * (glare_w * 0.65)
    lab_out[:, :, 2] = lab[:, :, 2] * (1.0 - glare_w * 0.65) + local_b * (glare_w * 0.65)

    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)
    return np.clip(np.round(rgb_out * 255.0), 0, 255).astype(np.uint8)


def delight_uv_albedo(
    albedo_f32: np.ndarray,
    observed_mask: np.ndarray,
    *,
    ao_map: np.ndarray | None = None,
    normal_ws: np.ndarray | None = None,
    zone_ids: np.ndarray | None = None,
    ao_strength: float = 0.38,
    directional_strength: float = 0.30,
) -> np.ndarray:
    """Apply bounded AO crevice shadow lift and per-zone low-frequency directional delighting.

    Parameters
    ----------
    albedo_f32: (H, W, 3) float32 sRGB albedo in [0, 1].
    observed_mask: (H, W) bool mask of texels populated from reference views.
    ao_map: Optional (H, W) float32 linear ambient occlusion in [0, 1].
    normal_ws: Optional (H, W, 3) float32 world-space unit normals.
    zone_ids: Optional (H, W) int32 material zone IDs (protects genuine dorsal/ventral contrast!).
    """
    out = np.clip(albedo_f32.astype(np.float32), 0.0, 1.0).copy()
    if not observed_mask.any():
        return out

    # 1. Bounded AO-coupled crevice shadow lift so shader AO does not double-darken creases
    if ao_map is not None and ao_strength > 0.0:
        ao_c = np.clip(ao_map.astype(np.float32), 0.35, 1.0)
        # Convert to linear light before lifting shadows, then back to sRGB
        lin = np.power(np.maximum(out, 0.0), 2.2)
        denom = 1.0 - float(ao_strength) * (1.0 - ao_c)
        denom = np.clip(denom, 0.58, 1.0)
        lifted = np.clip(lin / denom[:, :, None], 0.0, 1.0)
        lifted_srgb = np.power(lifted, 1.0 / 2.2)
        # Bound lift to preserve genuine dark pigments (no chalky shadow blow-up)
        max_lift = out + 0.14 * (1.0 - ao_c[:, :, None])
        lifted_srgb = np.minimum(lifted_srgb, max_lift)
        out[observed_mask] = lifted_srgb[observed_mask]

    # 2. Per-zone linear directional shading removal (L* ≈ c0 + c1*Nx + c2*Ny + c3*Nz)
    #    Strictly per-zone so dark dorsal vs cream ventral colors never contaminate each other!
    if normal_ws is not None and directional_strength > 0.0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0].copy()
        n_len = np.linalg.norm(normal_ws, axis=2)
        valid_n = observed_mask & (n_len > 0.5) & np.all(np.isfinite(normal_ws), axis=2)
        if zone_ids is None:
            groups = [valid_n]
        else:
            uniq = np.unique(zone_ids[valid_n])
            groups = [valid_n & (zone_ids == u) for u in uniq]

        for gmask in groups:
            cnt = int(np.sum(gmask))
            if cnt < 400:
                continue
            ys, xs = np.nonzero(gmask)
            # Subsample deterministically for fast robust least-squares fit
            stride = max(1, cnt // 12000)
            ys_s, xs_s = ys[::stride], xs[::stride]
            ns = normal_ws[ys_s, xs_s]
            ls = L[ys_s, xs_s]
            # Reject extreme luminance outliers inside the zone (speculars/eyes/seams)
            p10, p90 = np.percentile(ls, [10, 90])
            keep = (ls >= p10) & (ls <= p90)
            if int(np.sum(keep)) < 150:
                continue
            ns = ns[keep]
            ls = ls[keep]
            A = np.concatenate([np.ones((len(ns), 1), dtype=np.float32), ns.astype(np.float32)], axis=1)
            try:
                coef, _, _, _ = np.linalg.lstsq(A, ls, rcond=None)
            except np.linalg.LinAlgError:
                continue
            # Remove only the directional slope terms (keep DC c0 untouched!)
            n_all = normal_ws[gmask]
            dir_bias = n_all[:, 0] * coef[1] + n_all[:, 1] * coef[2] + n_all[:, 2] * coef[3]
            correction = np.clip(-dir_bias * float(directional_strength), -16.0, 16.0)
            L[gmask] = np.clip(L[gmask] + correction, 0.0, 100.0)

        lab[:, :, 0] = L
        out_dir = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        out[observed_mask] = out_dir[observed_mask]

    return out
