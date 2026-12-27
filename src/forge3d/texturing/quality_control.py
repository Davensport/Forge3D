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

    # 3. White / background contamination audit (skip if reference foreground itself is white)
    bc_f = bc.astype(np.float32) / 255.0
    luma = 0.2126 * bc_f[:, :, 0] + 0.7152 * bc_f[:, :, 1] + 0.0722 * bc_f[:, :, 2]
    loc_m = cv2.blur(luma, (5, 5))
    loc_sq = cv2.blur(luma * luma, (5, 5))
    loc_std = np.sqrt(np.maximum(loc_sq - loc_m * loc_m, 0.0))
    flat_white = island_mask & (np.min(bc, axis=2) >= 240) & (loc_std < (5.0 / 255.0))
    white_pct = round(100.0 * float(np.sum(flat_white)) / n_isl, 2)
    ref_is_white = ref_fg_luma_p90 is not None and float(ref_fg_luma_p90) >= 0.88
    if white_pct > 1.0 and not ref_is_white:
        warnings.append(
            QualityWarning(
                code="WHITE_BACKGROUND_CONTAMINATION",
                severity="warning",
                message=f"{white_pct:.2f}% of UV surface is flat near-white (possible background bleed or hallucination).",
                metric_value=white_pct,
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
