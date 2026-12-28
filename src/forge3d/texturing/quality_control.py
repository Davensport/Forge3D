"""Automated local texture & PBR quality control (D12 Local Runtime Autonomy).

Runs 100% offline inside Forge3D with zero external AI calls:
  - Audits reference utilization & per-view UV coverage
  - Audits UV coverage, fallback fill share & unresolved texels
  - Detects flat blown-white / background contamination not explained by reference colors
  - Validates PBR channel sanity (dimensions, variance, roughness/metallic plausibility)
  - Applies safe, targeted automatic corrections (e.g. dielectric wood metallic clamp)
"""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field


class QualityWarning(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"] = "warning"
    message: str
    metric_value: float = 0.0


class AutoCorrectionRecord(BaseModel):
    code: str
    description: str
    affected_pct: float = 0.0


class TextureQualityReport(BaseModel):
    ok: bool = True
    uv_island_pct: float = 0.0
    direct_reference_pct: float = 0.0
    ai_generated_pct: float = 0.0
    hybrid_blended_pct: float = 0.0
    fallback_fill_pct: float = 0.0
    unresolved_pct: float = 0.0
    white_contamination_pct: float = 0.0
    localized_white_island_max_pct: float = 0.0
    white_contaminated_island_count: int = 0
    black_contamination_pct: float = 0.0
    localized_black_island_max_pct: float = 0.0
    uv_seam_fringe_pct: float = 0.0
    roughness_mean: float = 0.0
    roughness_std: float = 0.0
    roughness_p10: float = 0.0
    roughness_p50: float = 0.0
    roughness_p90: float = 0.0
    metallic_mean: float = 0.0
    metallic_high_pct: float = 0.0
    ao_mean: float = 0.0
    warm_wood_metallic_pct: float = 0.0
    supplied_views: list[str] = Field(default_factory=list)
    geometry_used_views: list[str] = Field(default_factory=list)
    ai_conditioning_views: list[str] = Field(default_factory=list)
    projected_views: list[str] = Field(default_factory=list)
    unused_views: list[str] = Field(default_factory=list)
    per_view_coverage_pct: dict[str, float] = Field(default_factory=dict)
    view_rotations_deg: dict[str, int] = Field(default_factory=dict)
    warnings: list[QualityWarning] = Field(default_factory=list)
    auto_corrections: list[AutoCorrectionRecord] = Field(default_factory=list)


_ORGANIC_NON_METAL_CATEGORIES = {
    "organic",
    "creature",
    "vegetation",
}

_NON_METAL_PROP_CATEGORIES = {
    "furniture_prop",
    "prop",
    "architecture",
    "environment",
    "organic",
    "creature",
    "vegetation",
    "character",
}


def _detect_white_bleed_mask(
    bc: np.ndarray,
    island_mask: np.ndarray,
    *,
    ref_is_white: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect flat blown-white bleed, bright halos & desaturated strips on colored UV islands.

    Returns `(combined_bleed_mask, fringe_only_mask, fringe_pct)`.
    Preserves legitimate white/bright surfaces when `ref_is_white=True` and preserves neutral
    metal islands (where clean core saturation < 0.14).
    """
    n_isl = max(1, int(np.sum(island_mask)))
    empty = np.zeros(island_mask.shape, dtype=bool)
    if ref_is_white:
        return empty, empty, 0.0
    bc_f = bc.astype(np.float32) / 255.0
    luma = 0.2126 * bc_f[:, :, 0] + 0.7152 * bc_f[:, :, 1] + 0.0722 * bc_f[:, :, 2]
    max_c = np.max(bc_f, axis=2)
    min_c = np.min(bc_f, axis=2)
    sat = np.where(max_c > 1e-4, (max_c - min_c) / np.maximum(max_c, 1e-4), 0.0)
    loc_m = cv2.blur(luma, (5, 5))
    loc_sq = cv2.blur(luma * luma, (5, 5))
    loc_std = np.sqrt(np.maximum(loc_sq - loc_m * loc_m, 0.0))

    flat_white = island_mask & (np.min(bc, axis=2) >= 238) & (loc_std < (6.0 / 255.0))
    # Anti-aliased halo / rim strips next to darker wood/iron/colored surfaces
    dark_mat = island_mask & (luma < 0.65)
    near_dark = cv2.dilate(dark_mat.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 0
    near_flat_white = cv2.dilate(flat_white.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 0
    fringe = island_mask & (~flat_white) & (luma >= 0.80) & (sat <= 0.14) & near_dark & (near_flat_white | (min_c >= 0.72))
    # Also catch desaturated bright strips sitting on island borders
    er_isl = cv2.erode(island_mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
    rim_bleed = island_mask & (~er_isl) & (luma >= 0.82) & (sat <= 0.12) & near_dark

    # Per-island warm/colored dielectric rule: catches pale gray-white bleed gradients (rgb ~ 180-238, sat <= 0.18)
    # on wood/colored UV islands regardless of loc_std or misclassified metal_u8!
    colored_bleed = np.zeros(island_mask.shape, dtype=bool)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(island_mask.astype(np.uint8), connectivity=8)
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        x0 = int(stats[ci, cv2.CC_STAT_LEFT])
        y0 = int(stats[ci, cv2.CC_STAT_TOP])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
        roi_lbl = labels[y0 : y0 + bh, x0 : x0 + bw] == ci
        roi_luma = luma[y0 : y0 + bh, x0 : x0 + bw]
        roi_sat = sat[y0 : y0 + bh, x0 : x0 + bw]
        core = roi_lbl & (roi_luma < 0.70)
        if int(np.sum(core)) < 40:
            continue
        if float(np.median(roi_sat[core])) >= 0.20:
            # Warm/colored dielectric island: desaturated bright patch is background bleed!
            bad_roi = roi_lbl & (roi_luma >= 0.68) & (roi_sat <= 0.18)
            if bad_roi.any():
                colored_bleed[y0 : y0 + bh, x0 : x0 + bw] |= bad_roi

    combined = flat_white | fringe | rim_bleed | colored_bleed
    fringe_all = fringe | rim_bleed | colored_bleed
    fringe_pct = round(100.0 * float(np.sum(fringe_all)) / n_isl, 2)
    return combined, fringe_all, fringe_pct


def _island_contamination_stats(
    bad_mask: np.ndarray,
    island_mask: np.ndarray,
    *,
    min_island_px: int = 150,
    flag_pct: float = 8.0,
) -> tuple[float, int]:
    """Return `(max_island_contamination_pct, contaminated_island_count)` across UV islands."""
    if not bad_mask.any():
        return 0.0, 0
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(island_mask.astype(np.uint8), connectivity=8)
    max_pct = 0.0
    bad_cnt = 0
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < min_island_px:
            continue
        x0 = int(stats[ci, cv2.CC_STAT_LEFT])
        y0 = int(stats[ci, cv2.CC_STAT_TOP])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
        roi_lbl = labels[y0 : y0 + bh, x0 : x0 + bw] == ci
        roi_bad = bad_mask[y0 : y0 + bh, x0 : x0 + bw] & roi_lbl
        pct = 100.0 * float(np.sum(roi_bad)) / float(area)
        if pct > max_pct:
            max_pct = pct
        if pct >= flag_pct:
            bad_cnt += 1
    return round(max_pct, 2), bad_cnt


def _repair_localized_white_bleed(
    bc: np.ndarray,
    island_mask: np.ndarray,
    bleed_mask: np.ndarray,
    *,
    metal_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Material-aware per-island inpainting repairing white bleed without touching valid highlights.

    Processes each contaminated UV island strictly inside its own boundary so colors from
    neighboring iron/wood islands never bleed across gutters. Falls back to same-island
    clean median color when a thin spoke-side strip is heavily bleached.
    """
    if not bleed_mask.any():
        return bc, 0.0, np.zeros(island_mask.shape, dtype=bool)
    repaired = bc.copy()
    n_isl = max(1, int(np.sum(island_mask)))
    # Exclude high-metallic regions (polished steel/silver glints) from repair
    protect_metal = (metal_u8 >= 140) if metal_u8 is not None else np.zeros(island_mask.shape, dtype=bool)
    target_global = bleed_mask & island_mask & (~protect_metal)
    if not target_global.any():
        return bc, 0.0, np.zeros(island_mask.shape, dtype=bool)

    # Global clean fallback median in case an entire narrow UV island is bleached
    clean_global = island_mask & (~target_global)
    global_med = np.median(bc[clean_global], axis=0).astype(np.uint8) if clean_global.any() else np.array([128, 96, 64], dtype=np.uint8)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(island_mask.astype(np.uint8), connectivity=8)
    ker_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    repaired_mask = np.zeros(island_mask.shape, dtype=bool)
    fixed_px = 0
    for ci in range(1, n_cc):
        x0 = int(stats[ci, cv2.CC_STAT_LEFT])
        y0 = int(stats[ci, cv2.CC_STAT_TOP])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
        pad = 4
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(bc.shape[1], x0 + bw + pad), min(bc.shape[0], y0 + bh + pad)
        isl_roi = labels[ry0:ry1, rx0:rx1] == ci
        tgt_roi = target_global[ry0:ry1, rx0:rx1] & isl_roi
        n_tgt = int(np.sum(tgt_roi))
        if n_tgt == 0:
            continue
        # Dilate target by 3px strictly clipped to this UV island to remove soft white halo edges
        tgt_dil = (cv2.dilate(tgt_roi.astype(np.uint8), ker_dil, iterations=1) > 0) & isl_roi & (~protect_metal[ry0:ry1, rx0:rx1])
        clean_roi = isl_roi & (~tgt_dil)
        rgb_roi = repaired[ry0:ry1, rx0:rx1].copy()
        n_clean = int(np.sum(clean_roi))
        if n_clean < 24:
            # Almost the entire narrow island was white-contaminated; fill with global clean median
            rgb_roi[tgt_dil] = global_med
            repaired[ry0:ry1, rx0:rx1][tgt_dil] = rgb_roi[tgt_dil]
            repaired_mask[ry0:ry1, rx0:rx1] |= tgt_dil
            fixed_px += int(np.sum(tgt_dil))
            continue
        # Pre-seed gutter/outside-island pixels with this island's clean median so TELEA never pulls black gutters!
        isl_med = np.median(rgb_roi[clean_roi], axis=0).astype(np.uint8)
        work = rgb_roi.copy()
        work[~isl_roi] = isl_med
        inpaint_mask = tgt_dil.astype(np.uint8) * 255
        bgr_work = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
        bgr_fixed = cv2.inpaint(bgr_work, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        rgb_fixed = cv2.cvtColor(bgr_fixed, cv2.COLOR_BGR2RGB)
        repaired[ry0:ry1, rx0:rx1][tgt_dil] = rgb_fixed[tgt_dil]
        repaired_mask[ry0:ry1, rx0:rx1] |= tgt_dil
        fixed_px += int(np.sum(tgt_dil))

    return repaired, round(100.0 * float(fixed_px) / n_isl, 2), repaired_mask


def evaluate_and_correct_textures(
    pbr_maps: dict[str, Any],
    island_mask: np.ndarray,
    provenance: np.ndarray | None = None,
    *,
    asset_category: str = "prop",
    supplied_views: list[str] | None = None,
    geometry_used_views: list[str] | None = None,
    ai_conditioning_views: list[str] | None = None,
    projected_views: list[str] | None = None,
    unused_views: list[str] | None = None,
    per_view_coverage_pct: dict[str, float] | None = None,
    view_rotations_deg: dict[str, int] | None = None,
    ref_fg_luma_p90: float | None = None,
    enable_auto_corrections: bool = True,
) -> tuple[dict[str, Any], TextureQualityReport]:
    """Audit synthesized PBR maps & optionally apply safe automatic material corrections.

    `pbr_maps` must contain `base_color_rgb` (H,W,3 uint8), `roughness_u8` (H,W uint8),
    `metallic_u8` (H,W uint8), `ao_u8` (H,W uint8), and `orm_rgb` (H,W,3 uint8).
    """
    out = dict(pbr_maps)
    bc = np.asarray(out["base_color_rgb"], dtype=np.uint8)
    rough_u8 = np.asarray(out["roughness_u8"], dtype=np.uint8).copy()
    metal_u8 = np.asarray(out["metallic_u8"], dtype=np.uint8).copy()
    ao_u8 = np.asarray(out["ao_u8"], dtype=np.uint8)

    h, w = island_mask.shape
    warnings: list[QualityWarning] = []
    corrections: list[AutoCorrectionRecord] = []

    if bc.shape[:2] != (h, w) or rough_u8.shape != (h, w) or metal_u8.shape != (h, w) or ao_u8.shape != (h, w):
        warnings.append(
            QualityWarning(
                code="TEXTURE_DIMENSION_MISMATCH",
                severity="error",
                message=f"Texture map shapes do not match UV island mask ({h}x{w}).",
            )
        )
        return out, TextureQualityReport(ok=False, warnings=warnings)

    n_isl = int(np.sum(island_mask))
    uv_pct = round(100.0 * n_isl / max(1, h * w), 2)
    if n_isl == 0:
        warnings.append(
            QualityWarning(code="EMPTY_UV_ISLANDS", severity="error", message="No valid UV island pixels found.")
        )
        return out, TextureQualityReport(ok=False, uv_island_pct=0.0, warnings=warnings)

    # 1. Coverage & Provenance audit
    direct_pct = ai_pct = hybrid_pct = fallback_pct = unresolved_pct = 0.0
    if provenance is not None and provenance.shape == (h, w):
        p = provenance[island_mask]
        direct_pct = round(100.0 * float(np.sum((p >= 1) & (p <= 3))) / n_isl, 2)
        ai_pct = round(100.0 * float(np.sum(p == 4)) / n_isl, 2)
        hybrid_pct = round(100.0 * float(np.sum(p == 5)) / n_isl, 2)
        fallback_pct = round(100.0 * float(np.sum(p == 6)) / n_isl, 2)
        unresolved_pct = round(100.0 * float(np.sum(p == 0)) / n_isl, 2)

        if unresolved_pct > 0.5:
            warnings.append(
                QualityWarning(
                    code="UNCOVERED_UV_SURFACE",
                    severity="warning",
                    message=f"{unresolved_pct:.2f}% of UV surface remained unresolved after completion.",
                    metric_value=unresolved_pct,
                )
            )
        if fallback_pct > 25.0:
            warnings.append(
                QualityWarning(
                    code="EXCESSIVE_FALLBACK_TEXTURE",
                    severity="warning",
                    message=f"{fallback_pct:.1f}% of UV surface relied on procedural fallback fill.",
                    metric_value=fallback_pct,
                )
            )

    # 2. Reference utilization audit
    s_views = list(supplied_views or [])
    g_views = list(geometry_used_views or [])
    ai_views = list(ai_conditioning_views or [])
    p_views = list(projected_views or [])
    u_views = list(unused_views or [])
    pvc = dict(per_view_coverage_pct or {})
    rots = dict(view_rotations_deg or {})

    if u_views:
        warnings.append(
            QualityWarning(
                code="UNUSED_SUPPLIED_REFERENCE",
                severity="warning",
                message=f"Supplied reference slot(s) not directly projected: {', '.join(u_views)}.",
                metric_value=float(len(u_views)),
            )
        )
    for vn, cov_v in pvc.items():
        if vn in p_views and float(cov_v) < 1.0:
            warnings.append(
                QualityWarning(
                    code="LOW_VIEW_COVERAGE",
                    severity="info",
                    message=f"Projected view '{vn}' contributed only {float(cov_v):.2f}% UV coverage.",
                    metric_value=float(cov_v),
                )
            )

    # 3. Material-aware, locality-aware white / background contamination audit & safe repair
    bc_f = bc.astype(np.float32) / 255.0
    luma = 0.2126 * bc_f[:, :, 0] + 0.7152 * bc_f[:, :, 1] + 0.0722 * bc_f[:, :, 2]
    ref_is_white = ref_fg_luma_p90 is not None and float(ref_fg_luma_p90) >= 0.88
    bleed_mask, _fringe_mask, fringe_pct = _detect_white_bleed_mask(bc, island_mask, ref_is_white=ref_is_white)
    # Exclude highly metallic bright steel/silver speculars from white-bleed detection
    bleed_dielectric = bleed_mask & ((metal_u8 < 140) | (np.min(bc, axis=2) >= 242))
    pre_white_pct = round(100.0 * float(np.sum(bleed_dielectric)) / n_isl, 2)
    pre_loc_white_max, pre_white_bad_islands = _island_contamination_stats(
        bleed_dielectric, island_mask, min_island_px=150, flag_pct=8.0
    )

    white_pct = pre_white_pct
    loc_white_max = pre_loc_white_max
    white_bad_islands = pre_white_bad_islands

    if (pre_white_pct > 0.6 or pre_loc_white_max >= 8.0) and not ref_is_white:
        warnings.append(
            QualityWarning(
                code="WHITE_BACKGROUND_CONTAMINATION",
                severity="warning",
                message=(
                    f"White bleed detected: global={pre_white_pct:.2f}%, worst UV island={pre_loc_white_max:.1f}% "
                    f"({pre_white_bad_islands} contaminated island(s))."
                ),
                metric_value=max(pre_white_pct, pre_loc_white_max),
            )
        )

    if enable_auto_corrections and (not ref_is_white) and (pre_white_pct > 0.3 or pre_loc_white_max >= 6.0):
        # Include ANY colored-island desaturated bright patch regardless of misclassified metal_u8
        eff_metal = np.where(bleed_mask, np.uint8(0), metal_u8)
        bc_repaired, fixed_pct, repaired_mask = _repair_localized_white_bleed(
            bc, island_mask, bleed_mask, metal_u8=eff_metal
        )
        if fixed_pct > 0.0:
            # Clamp repaired white-bleed texels back to dielectric matte wood/surface bounds
            metal_u8[repaired_mask] = 0
            rough_u8[repaired_mask] = np.maximum(rough_u8[repaired_mask], 168)
            # Re-dilate cleaned island edges into gutters so old white gutters cannot bleed via mipmaps!
            from forge3d.texturing.unseen_fill import dilate_into_gutter

            bc = dilate_into_gutter(bc_repaired, island_mask, 12)
            metal_u8 = dilate_into_gutter(metal_u8, island_mask, 12)
            rough_u8 = dilate_into_gutter(rough_u8, island_mask, 12)
            out["base_color_rgb"] = bc
            out["metallic_u8"] = metal_u8
            out["roughness_u8"] = rough_u8
            out["orm_rgb"] = np.stack([ao_u8, rough_u8, metal_u8], axis=2)
            bc_f = bc.astype(np.float32) / 255.0
            luma = 0.2126 * bc_f[:, :, 0] + 0.7152 * bc_f[:, :, 1] + 0.0722 * bc_f[:, :, 2]
            bleed_mask, _fringe_mask, fringe_pct = _detect_white_bleed_mask(bc, island_mask, ref_is_white=ref_is_white)
            bleed_dielectric = bleed_mask & ((metal_u8 < 140) | (np.min(bc, axis=2) >= 242))
            white_pct = round(100.0 * float(np.sum(bleed_dielectric)) / n_isl, 2)
            loc_white_max, white_bad_islands = _island_contamination_stats(
                bleed_dielectric, island_mask, min_island_px=150, flag_pct=8.0
            )
            corrections.append(
                AutoCorrectionRecord(
                    code="WHITE_BLEED_ISLAND_REPAIR",
                    description=(
                        f"Repaired localized white background bleed via per-island Telea inpainting + gutter re-dilation "
                        f"(pre: global={pre_white_pct:.2f}%, max_island={pre_loc_white_max:.1f}% -> "
                        f"post: global={white_pct:.2f}%, max_island={loc_white_max:.1f}%)."
                    ),
                    affected_pct=fixed_pct,
                )
            )
            if white_pct > 0.6 or loc_white_max >= 8.0:
                warnings.append(
                    QualityWarning(
                        code="LOCALIZED_WHITE_CONTAMINATION",
                        severity="warning",
                        message=(
                            f"Residual white bleed after repair: global={white_pct:.2f}%, "
                            f"worst UV island={loc_white_max:.1f}% ({white_bad_islands} island(s))."
                        ),
                        metric_value=max(white_pct, loc_white_max),
                    )
                )

    # 3b. Localized black contamination audit (non-dark material assets)
    luma_p50 = float(np.median(luma[island_mask]))
    black_mask = island_mask & (np.max(bc, axis=2) <= 10)
    black_pct = round(100.0 * float(np.sum(black_mask)) / n_isl, 2)
    loc_black_max, black_bad_islands = _island_contamination_stats(
        black_mask, island_mask, min_island_px=150, flag_pct=10.0
    )
    if luma_p50 > 0.25 and (black_pct > 1.5 or loc_black_max >= 10.0):
        warnings.append(
            QualityWarning(
                code="LOCALIZED_BLACK_CONTAMINATION",
                severity="warning",
                message=(
                    f"Dark/black contamination detected: global={black_pct:.2f}%, worst UV island={loc_black_max:.1f}% "
                    f"({black_bad_islands} island(s))."
                ),
                metric_value=max(black_pct, loc_black_max),
            )
        )

    # 4. PBR Material plausibility & safe automatic correction (warm wood metallic contamination)
    hsv = cv2.cvtColor(bc_f, cv2.COLOR_RGB2HSV)
    warm_wood_px = (
        island_mask
        & (hsv[:, :, 0] >= 12.0)
        & (hsv[:, :, 0] <= 42.0)
        & (hsv[:, :, 1] >= 0.28)
        & (hsv[:, :, 2] >= 0.22)
        & (hsv[:, :, 2] <= 0.82)
    )
    wood_bad = warm_wood_px & ((metal_u8 > 89) | (rough_u8 < 115))  # metallic > 0.35 or roughness < 0.45
    wood_bad_pct = round(100.0 * float(np.sum(wood_bad)) / max(1, int(np.sum(warm_wood_px))), 2) if warm_wood_px.any() else 0.0
    wood_bad_island_pct = round(100.0 * float(np.sum(wood_bad)) / n_isl, 2)

    cat_l = str(asset_category or "").lower()
    if wood_bad_island_pct > 1.5 and cat_l in _NON_METAL_PROP_CATEGORIES:
        if enable_auto_corrections:
            metal_u8[wood_bad] = 0
            rough_u8[wood_bad] = np.maximum(rough_u8[wood_bad], 168)  # >= 0.66 matte dielectric floor
            out["metallic_u8"] = metal_u8
            out["roughness_u8"] = rough_u8
            out["orm_rgb"] = np.stack([ao_u8, rough_u8, metal_u8], axis=2)
            corrections.append(
                AutoCorrectionRecord(
                    code="WOOD_DIELECTRIC_CLAMP",
                    description="Clamped suspicious metallic/glossy warm-wood texels to matte dielectric bounds (M=0, R>=0.66).",
                    affected_pct=wood_bad_island_pct,
                )
            )
        else:
            warnings.append(
                QualityWarning(
                    code="SUSPICIOUS_WOOD_METALLIC",
                    severity="warning",
                    message=f"{wood_bad_island_pct:.2f}% of warm-wood UV area had metallic>0.35 or roughness<0.45.",
                    metric_value=wood_bad_island_pct,
                )
            )

    r_vals = rough_u8[island_mask].astype(np.float32) / 255.0
    m_vals = metal_u8[island_mask].astype(np.float32) / 255.0
    ao_vals = ao_u8[island_mask].astype(np.float32) / 255.0
    r_std = float(np.std(r_vals))
    m_high_pct = round(100.0 * float(np.mean(m_vals > 0.5)), 2)

    if r_std < 0.015:
        warnings.append(
            QualityWarning(
                code="UNIFORM_ROUGHNESS_MAP",
                severity="warning",
                message=f"Roughness variation is very low (std={r_std:.3f}); surface may look uniform or plastic.",
                metric_value=round(r_std, 4),
            )
        )
    if cat_l in _ORGANIC_NON_METAL_CATEGORIES and m_high_pct > 30.0:
        warnings.append(
            QualityWarning(
                code="EXCESSIVE_METALLIC_ON_ORGANIC",
                severity="warning",
                message=f"{m_high_pct:.1f}% of organic '{cat_l}' surface is assigned metallic > 0.5.",
                metric_value=m_high_pct,
            )
        )

    has_errors = any(w_item.severity == "error" for w_item in warnings)
    report = TextureQualityReport(
        ok=not has_errors,
        uv_island_pct=uv_pct,
        direct_reference_pct=direct_pct,
        ai_generated_pct=ai_pct,
        hybrid_blended_pct=hybrid_pct,
        fallback_fill_pct=fallback_pct,
        unresolved_pct=unresolved_pct,
        white_contamination_pct=white_pct,
        localized_white_island_max_pct=loc_white_max,
        white_contaminated_island_count=white_bad_islands,
        black_contamination_pct=black_pct,
        localized_black_island_max_pct=loc_black_max,
        uv_seam_fringe_pct=fringe_pct,
        roughness_mean=round(float(np.mean(r_vals)), 3),
        roughness_std=round(r_std, 3),
        roughness_p10=round(float(np.percentile(r_vals, 10)), 3),
        roughness_p50=round(float(np.percentile(r_vals, 50)), 3),
        roughness_p90=round(float(np.percentile(r_vals, 90)), 3),
        metallic_mean=round(float(np.mean(m_vals)), 3),
        metallic_high_pct=m_high_pct,
        ao_mean=round(float(np.mean(ao_vals)), 3),
        warm_wood_metallic_pct=wood_bad_pct,
        supplied_views=s_views,
        geometry_used_views=g_views,
        ai_conditioning_views=ai_views,
        projected_views=p_views,
        unused_views=u_views,
        per_view_coverage_pct=pvc,
        view_rotations_deg=rots,
        warnings=warnings,
        auto_corrections=corrections,
    )
    return out, report
