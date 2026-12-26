"""Reference-to-model visual silhouette comparison engine (no RGB-vs-clay distortion, no ref warping)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from forge3d.inspection.schemas import (
    AsymmetryComparisonResult,
    DiscrepancyRegion,
    FindingSeverity,
    FindingSourceType,
    InspectionFinding,
    ReferenceComparisonSummary,
    RegistrationTransform,
    ViewComparisonResult,
)

logger = logging.getLogger(__name__)


def extract_foreground_mask(image_path: str | Path) -> np.ndarray:
    """Extract clean boolean foreground mask from a reference or rendered image without modifying source."""
    p = Path(image_path)
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {p}")

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        if int(np.min(alpha)) < 245 and int(np.max(alpha)) > 15:
            mask = (alpha > 20).astype(np.uint8)
            return _clean_mask(mask)

    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img[:, :, :3]

    # Sample border pixels as background reference color
    h, w = bgr.shape[:2]
    border = max(4, min(h, w) // 24)
    samples = np.concatenate(
        [
            bgr[:border, :].reshape(-1, 3),
            bgr[-border:, :].reshape(-1, 3),
            bgr[:, :border].reshape(-1, 3),
            bgr[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_med = np.median(samples, axis=0)
    diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
    # Adaptive threshold based on border variance
    border_dist = np.linalg.norm(samples - bg_med[None, :], axis=1)
    thresh = max(18.0, float(np.percentile(border_dist, 98)) * 2.1)
    mask = (diff > thresh).astype(np.uint8)
    if mask.sum() < (h * w * 0.01) or mask.sum() > (h * w * 0.98):
        # Fallback to Otsu threshold on grayscale luminance difference
        gray_d = np.clip(diff, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(gray_d, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _clean_mask(mask)


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m > 127


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _transform_mask_isotropic(mask: np.ndarray, scale: float, tx: float, ty: float, out_h: int, out_w: int) -> np.ndarray:
    """Apply uniform isotropic scale + translation ONLY (never stretches aspect ratio)."""
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        mask.astype(np.uint8) * 255,
        M,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 127


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter) / float(union) if union > 0 else 0.0


def _align_render_to_reference(
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
) -> tuple[np.ndarray, RegistrationTransform]:
    """Align rendered silhouette mask isotropically onto reference canvas without warping reference."""
    rh, rw = ref_mask.shape
    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    if rb is None or mb is None:
        return np.zeros_like(ref_mask, dtype=bool), RegistrationTransform(
            scale=1.0, tx=0.0, ty=0.0, confidence=0.0, low_confidence=True
        )

    rx0, ry0, rx1, ry1 = rb
    mx0, my0, mx1, my1 = mb
    ref_w, ref_h = max(1, rx1 - rx0), max(1, ry1 - ry0)
    ren_w, ren_h = max(1, mx1 - mx0), max(1, my1 - my0)
    ref_cx, ref_cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
    ren_cx, ren_cy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5

    # Initial uniform scale matching height (primary) and width (secondary)
    s_h = ref_h / ren_h
    s_w = ref_w / ren_w
    s0 = 0.5 * (s_h + s_w)

    # Evaluate on a downsampled canvas using the SAME pixel scale factor for both ref and render
    work_scale = min(1.0, 192.0 / max(rh, rw))
    wh, ww = max(32, int(round(rh * work_scale))), max(32, int(round(rw * work_scale)))
    rsh, rsw = max(16, int(round(ren_mask.shape[0] * work_scale))), max(16, int(round(ren_mask.shape[1] * work_scale)))
    ref_sm = cv2.resize(ref_mask.astype(np.uint8) * 255, (ww, wh), interpolation=cv2.INTER_NEAREST) > 127
    ren_sm = cv2.resize(ren_mask.astype(np.uint8) * 255, (rsw, rsh), interpolation=cv2.INTER_NEAREST) > 127

    best_iou = -1.0
    best_params = (s0, ref_cx - s0 * ren_cx, ref_cy - s0 * ren_cy)

    # Coarse search over uniform scale around [min(s_h, s_w)*0.9 .. max(s_h, s_w)*1.1]
    s_lo = max(0.05, min(s_h, s_w) * 0.88)
    s_hi = min(20.0, max(s_h, s_w) * 1.12)
    shift_range = max(6.0, max(ref_w, ref_h) * 0.08) * work_scale
    for sc in np.linspace(s_lo, s_hi, 7):
        base_tx = (ref_cx - sc * ren_cx) * work_scale
        base_ty = (ref_cy - sc * ren_cy) * work_scale
        for dtx in np.linspace(-shift_range, shift_range, 5):
            for dty in np.linspace(-shift_range, shift_range, 5):
                # In downsampled space, ren_sm already scaled by work_scale so scale ratio stays `sc`
                w_m = _transform_mask_isotropic(ren_sm, float(sc), float(base_tx + dtx), float(base_ty + dty), wh, ww)
                score = _iou(ref_sm, w_m)
                if score > best_iou:
                    best_iou = score
                    best_params = (
                        float(sc),
                        float((base_tx + dtx) / work_scale),
                        float((base_ty + dty) / work_scale),
                    )

    sc, tx, ty = best_params
    aligned_full = _transform_mask_isotropic(ren_mask, sc, tx, ty, rh, rw)
    full_iou = _iou(ref_mask, aligned_full)

    ref_ar = ref_w / ref_h
    ren_ar = ren_w / ren_h
    ar_ratio = min(ref_ar, ren_ar) / max(ref_ar, ren_ar, 1e-5)
    # Confidence reflects both silhouette agreement and pose/aspect consistency
    conf = float(np.clip(0.65 * full_iou + 0.35 * ar_ratio, 0.0, 1.0))
    low_conf = full_iou < 0.50 or ar_ratio < 0.65
    return aligned_full, RegistrationTransform(
        scale=round(sc, 5),
        tx=round(tx, 2),
        ty=round(ty, 2),
        confidence=round(conf, 3),
        low_confidence=low_conf,
        method="isotropic_centroid_iou",
    )


def _boundary_distances(ref_mask: np.ndarray, ren_mask: np.ndarray) -> tuple[float, float]:
    """Symmetric normalized boundary distance (mean & 95th percentile Hausdorff) via distanceTransform."""
    def _edges(m: np.ndarray) -> np.ndarray:
        u8 = m.astype(np.uint8) * 255
        er = cv2.erode(u8, np.ones((3, 3), dtype=np.uint8))
        return (u8 > 0) & (er == 0)

    e_ref = _edges(ref_mask)
    e_ren = _edges(ren_mask)
    if not np.any(e_ref) or not np.any(e_ren):
        return 1.0, 1.0

    rb = _mask_bbox(ref_mask)
    assert rb is not None
    diag = float(np.hypot(rb[2] - rb[0], rb[3] - rb[1]))
    diag = max(diag, 1.0)

    dt_ref = cv2.distanceTransform((~e_ref).astype(np.uint8), cv2.DIST_L2, 3)
    dt_ren = cv2.distanceTransform((~e_ren).astype(np.uint8), cv2.DIST_L2, 3)
    d_ren_to_ref = dt_ref[e_ren]
    d_ref_to_ren = dt_ren[e_ref]
    all_d = np.concatenate((d_ren_to_ref, d_ref_to_ren))
    return float(np.mean(all_d) / diag), float(np.percentile(all_d, 95) / diag)


def _proportion_bands(ref_mask: np.ndarray, ren_mask: np.ndarray, n_bands: int = 5) -> tuple[float, list[float], list[float]]:
    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    if rb is None or mb is None:
        return 0.0, [], []

    def _widths(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> list[float]:
        x0, y0, x1, y1 = bbox
        bw = max(1.0, float(x1 - x0))
        bh = max(1.0, float(y1 - y0))
        out: list[float] = []
        for i in range(n_bands):
            sy = int(round(y0 + bh * (i / n_bands)))
            ey = int(round(y0 + bh * ((i + 1) / n_bands)))
            strip = mask[sy : max(sy + 1, ey), x0:x1]
            row_w = np.sum(strip, axis=1)
            out.append(round(float(np.mean(row_w)) / bw, 3))
        return out

    w_ref = _widths(ref_mask, rb)
    w_ren = _widths(ren_mask, mb)
    diffs = [abs(a - b) for a, b in zip(w_ref, w_ren)]
    agreement = float(np.clip(1.0 - np.mean(diffs), 0.0, 1.0))
    return round(agreement, 3), w_ref, w_ren


def _contour_similarity(ref_mask: np.ndarray, ren_mask: np.ndarray) -> float:
    def _largest_contour(m: np.ndarray):
        cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        return max(cnts, key=cv2.contourArea)

    c1 = _largest_contour(ref_mask)
    c2 = _largest_contour(ren_mask)
    if c1 is None or c2 is None:
        return 0.0
    dist = float(cv2.matchShapes(c1, c2, cv2.CONTOURS_MATCH_I1, 0.0))
    # Map Hu distance [0..inf) cleanly to [1..0]
    return round(float(1.0 / (1.0 + dist * 2.0)), 3)


def _extract_discrepancy_regions(diff_mask: np.ndarray, ref_area: int, kind: str, min_ratio: float = 0.008) -> list[DiscrepancyRegion]:
    if ref_area <= 0 or not np.any(diff_mask):
        return []
    h, w = diff_mask.shape
    num_lbl, _lbls, stats, _ = cv2.connectedComponentsWithStats(diff_mask.astype(np.uint8), connectivity=8)
    regions: list[DiscrepancyRegion] = []
    for i in range(1, num_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        ratio = float(area) / float(ref_area)
        if ratio < min_ratio:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        regions.append(
            DiscrepancyRegion(
                kind=kind,  # type: ignore[arg-type]
                bbox_norm=[round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)],
                area_ratio=round(ratio, 4),
                pixel_count=area,
            )
        )
    regions.sort(key=lambda r: r.area_ratio, reverse=True)
    return regions[:10]


def _render_overlay_png(ref_mask: np.ndarray, aligned_ren_mask: np.ndarray, out_path: Path) -> None:
    """Save RGBA comparison overlay: Red=missing, Blue=excess, Neutral Gray=overlap."""
    h, w = ref_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    overlap = ref_mask & aligned_ren_mask
    missing = ref_mask & (~aligned_ren_mask)
    excess = aligned_ren_mask & (~ref_mask)

    rgba[overlap] = (175, 182, 190, 210)  # Neutral overlap
    rgba[missing] = (235, 64, 52, 235)    # Red: potentially missing geometry
    rgba[excess] = (52, 132, 235, 235)    # Blue: potentially excessive geometry

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV expects BGRA
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(out_path), bgra)


def compare_view_silhouette(
    view: str,
    reference_path: str | Path,
    render_path: str | Path,
    silhouette_path: str | Path | None = None,
    overlay_output_path: str | Path | None = None,
) -> ViewComparisonResult:
    """Compare one canonical reference image against its matching rendered orthographic view."""
    ref_p = Path(reference_path)
    ren_p = Path(render_path)
    sil_p = Path(silhouette_path) if silhouette_path else ren_p

    ref_mask = extract_foreground_mask(ref_p)
    ren_mask = extract_foreground_mask(sil_p if sil_p.exists() else ren_p)
    aligned_ren, reg = _align_render_to_reference(ref_mask, ren_mask)

    inter = int(np.sum(ref_mask & aligned_ren))
    union = int(np.sum(ref_mask | aligned_ren))
    ref_area = int(np.sum(ref_mask))
    ren_area = int(np.sum(aligned_ren))

    iou = float(inter) / float(union) if union > 0 else 0.0
    precision = float(inter) / float(ren_area) if ren_area > 0 else 0.0
    recall = float(inter) / float(ref_area) if ref_area > 0 else 0.0

    bd_mean, bd_p95 = _boundary_distances(ref_mask, aligned_ren)
    prop_agree, w_ref, w_ren = _proportion_bands(ref_mask, aligned_ren)
    contour_sim = _contour_similarity(ref_mask, aligned_ren)

    rb = _mask_bbox(ref_mask)
    mb = _mask_bbox(ren_mask)
    ref_ar = ((rb[2] - rb[0]) / max(1.0, rb[3] - rb[1])) if rb else 1.0
    ren_ar = ((mb[2] - mb[0]) / max(1.0, mb[3] - mb[1])) if mb else 1.0
    ar_diff = abs(ref_ar - ren_ar)

    missing_regs = _extract_discrepancy_regions(ref_mask & (~aligned_ren), ref_area, "missing")
    excess_regs = _extract_discrepancy_regions(aligned_ren & (~ref_mask), ref_area, "excess")

    notes: list[str] = []
    if reg.low_confidence:
        notes.append(
            "Low alignment confidence (possible camera angle, perspective, or pose mismatch between reference and orthographic render)."
        )

    overlay_str = ""
    if overlay_output_path is not None:
        out_p = Path(overlay_output_path)
        _render_overlay_png(ref_mask, aligned_ren, out_p)
        overlay_str = str(out_p)

    return ViewComparisonResult(
        view=view,
        reference_path=str(ref_p),
        render_path=str(ren_p),
        silhouette_path=str(sil_p) if sil_p.exists() else "",
        overlay_path=overlay_str,
        registration=reg,
        silhouette_iou=round(iou, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        boundary_distance_mean_norm=round(bd_mean, 4),
        boundary_distance_p95_norm=round(bd_p95, 4),
        ref_aspect_ratio=round(ref_ar, 3),
        render_aspect_ratio=round(ren_ar, 3),
        aspect_ratio_diff=round(ar_diff, 3),
        proportion_band_agreement=prop_agree,
        proportion_band_widths_ref=w_ref,
        proportion_band_widths_render=w_ren,
        contour_similarity=contour_sim,
        missing_regions=missing_regs,
        excess_regions=excess_regs,
        alignment_confidence=reg.confidence,
        low_confidence=reg.low_confidence,
        confidence_notes=notes,
    )


def _crop_and_resize_mask(mask: np.ndarray, size: int = 192) -> np.ndarray | None:
    b = _mask_bbox(mask)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    # Fit isotropically inside square canvas (no stretching)
    ch, cw = crop.shape
    sc = (size * 0.88) / max(ch, cw, 1)
    nh, nw = max(1, int(round(ch * sc))), max(1, int(round(cw * sc)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
    canvas = np.zeros((size, size), dtype=bool)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _self_lr_asymmetry(mask: np.ndarray) -> float | None:
    """Measure horizontal reflection asymmetry of a single silhouette mask (0=symmetric, 1=disjoint)."""
    m = _crop_and_resize_mask(mask, size=192)
    if m is None:
        return None
    flipped = np.fliplr(m)
    return round(1.0 - _iou(m, flipped), 4)


def _pair_lr_asymmetry(left_mask: np.ndarray, right_mask: np.ndarray) -> float | None:
    """Compare mirrored anatomical Left vs Right silhouettes (0=symmetric sides, 1=completely different)."""
    lm = _crop_and_resize_mask(left_mask, size=192)
    rm = _crop_and_resize_mask(right_mask, size=192)
    if lm is None or rm is None:
        return None
    rm_flip = np.fliplr(rm)
    return round(1.0 - _iou(lm, rm_flip), 4)


def analyze_asymmetry_consistency(
    reference_paths: dict[str, Path],
    render_silhouette_paths: dict[str, Path],
) -> AsymmetryComparisonResult:
    """Compare intentional asymmetry in references against the generated model's asymmetry."""
    ref_lr: float | None = None
    ren_lr: float | None = None
    ref_front_lr: float | None = None
    ren_front_lr: float | None = None

    if "left" in reference_paths and "right" in reference_paths:
        ref_lr = _pair_lr_asymmetry(
            extract_foreground_mask(reference_paths["left"]),
            extract_foreground_mask(reference_paths["right"]),
        )
    if "left" in render_silhouette_paths and "right" in render_silhouette_paths:
        ren_lr = _pair_lr_asymmetry(
            extract_foreground_mask(render_silhouette_paths["left"]),
            extract_foreground_mask(render_silhouette_paths["right"]),
        )
    if "front" in reference_paths:
        ref_front_lr = _self_lr_asymmetry(extract_foreground_mask(reference_paths["front"]))
    if "front" in render_silhouette_paths:
        ren_front_lr = _self_lr_asymmetry(extract_foreground_mask(render_silhouette_paths["front"]))

    if ref_lr is None and ref_front_lr is None:
        return AsymmetryComparisonResult(available=False, summary="Insufficient side/front views for asymmetry analysis.")

    # Use side-pair asymmetry primarily, falling back to front self-asymmetry
    ref_asym = ref_lr if ref_lr is not None else (ref_front_lr or 0.0)
    ren_asym = ren_lr if ren_lr is not None else (ren_front_lr or 0.0)
    diff = abs(ref_asym - ren_asym)
    consistency = round(float(np.clip(1.0 - diff * 2.0, 0.0, 1.0)), 3)

    # Flag only when references CLEARLY have asymmetry and the render lost it (possible mirroring/duplication)
    # Intentional asymmetric armor matched by the render is NOT flagged!
    pot_dup = (ref_asym >= 0.08) and (ren_asym < ref_asym * 0.45) and (diff >= 0.05)
    pot_missing = (ref_asym >= 0.12) and (ren_asym < 0.05)

    if pot_dup:
        summary = (
            f"Reference views exhibit asymmetry ({ref_asym:.2f}) whereas the rendered model appears "
            f"more symmetric ({ren_asym:.2f}) — possible mirrored duplication or missing one-sided feature."
        )
    elif ref_asym >= 0.08:
        summary = (
            f"Intentional reference asymmetry detected ({ref_asym:.2f}); rendered model asymmetry is {ren_asym:.2f} "
            f"(consistency {consistency:.2f})."
        )
    else:
        summary = f"References are largely symmetric ({ref_asym:.2f}); rendered model asymmetry is {ren_asym:.2f}."

    return AsymmetryComparisonResult(
        available=True,
        ref_lr_asymmetry_score=ref_lr,
        render_lr_asymmetry_score=ren_lr,
        ref_front_lr_asymmetry=ref_front_lr,
        render_front_lr_asymmetry=ren_front_lr,
        asymmetry_consistency=consistency,
        potential_mirrored_duplication=pot_dup,
        potential_missing_asymmetry=pot_missing,
        summary=summary,
    )


def compare_references_to_renders(
    reference_paths: dict[str, Path],
    rendered_files: dict[str, dict[str, str]],
    overlay_dir: str | Path,
) -> ReferenceComparisonSummary:
    """Run quantitative silhouette & asymmetry comparisons across all matching canonical views."""
    out_dir = Path(overlay_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ViewComparisonResult] = []
    sil_paths: dict[str, Path] = {}

    for view_key, ref_path in reference_paths.items():
        if view_key not in rendered_files or not ref_path.exists():
            continue
        vf = rendered_files[view_key]
        clay_p = vf.get("clay")
        sil_p = vf.get("silhouette") or clay_p
        if not clay_p or not Path(clay_p).exists():
            continue
        if sil_p and Path(sil_p).exists():
            sil_paths[view_key] = Path(sil_p)
        overlay_p = out_dir / f"{view_key}_overlay.png"
        try:
            res = compare_view_silhouette(
                view=view_key,
                reference_path=ref_path,
                render_path=clay_p,
                silhouette_path=sil_p,
                overlay_output_path=overlay_p,
            )
            results.append(res)
        except Exception as exc:
            logger.warning("Reference comparison failed for view '%s': %s", view_key, exc)

    asym = analyze_asymmetry_consistency(reference_paths, sil_paths)
    hi_conf = [r for r in results if not r.low_confidence]
    basis = hi_conf if hi_conf else results

    mean_iou = round(float(np.mean([r.silhouette_iou for r in basis])), 4) if basis else None
    mean_prop = round(float(np.mean([r.proportion_band_agreement for r in basis])), 4) if basis else None
    mean_bd = round(float(np.mean([r.boundary_distance_mean_norm for r in basis])), 4) if basis else None
    low_cnt = sum(1 for r in results if r.low_confidence)
    notes: list[str] = []
    if low_cnt > 0:
        notes.append(
            f"{low_cnt}/{len(results)} view(s) had low alignment confidence; treat those silhouette scores as indicative only."
        )
    notes.append("Comparisons use isotropic silhouette masks only (no RGB-vs-clay scoring, no reference stretching).")

    return ReferenceComparisonSummary(
        views=results,
        asymmetry=asym,
        mean_silhouette_iou=mean_iou,
        mean_proportion_agreement=mean_prop,
        mean_boundary_distance_norm=mean_bd,
        low_confidence_view_count=low_cnt,
        notes=notes,
    )


def comparison_to_findings(summary: ReferenceComparisonSummary) -> list[InspectionFinding]:
    """Emit structured quantitative findings for significant silhouette discrepancies."""
    findings: list[InspectionFinding] = []
    for vr in summary.views:
        if vr.low_confidence:
            findings.append(
                InspectionFinding(
                    category="reference_alignment",
                    region_label=f"{vr.view.title()} View",
                    description=(
                        f"Low silhouette alignment confidence on '{vr.view}' view "
                        f"(IoU={vr.silhouette_iou:.2f}, confidence={vr.alignment_confidence:.2f}). "
                        "Reference camera angle or perspective may differ from orthographic render."
                    ),
                    severity=FindingSeverity.INFORMATIONAL,
                    confidence=vr.alignment_confidence,
                    source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                    detection_method="isotropic_silhouette_alignment",
                    insufficient_evidence=True,
                    supporting_evidence=[
                        f"silhouette_iou={vr.silhouette_iou:.3f}",
                        f"aspect_ratio_diff={vr.aspect_ratio_diff:.3f}",
                    ],
                    relevant_reference_image=vr.reference_path,
                    relevant_rendered_view=vr.render_path,
                    overlay_image=vr.overlay_path,
                    view_name=vr.view,
                    recommended_correction="Inspect overlay visually; supply matching orthographic view if precise silhouette metrics are needed.",
                )
            )
            continue

        if vr.silhouette_iou < 0.80:
            sev = FindingSeverity.HIGH if vr.silhouette_iou < 0.65 else FindingSeverity.MEDIUM
            findings.append(
                InspectionFinding(
                    category="silhouette_mismatch",
                    region_label=f"{vr.view.title()} View",
                    description=(
                        f"Silhouette disagreement on '{vr.view}' view: IoU={vr.silhouette_iou:.2f}, "
                        f"proportion agreement={vr.proportion_band_agreement:.2f}, "
                        f"boundary distance={vr.boundary_distance_mean_norm:.3f}."
                    ),
                    severity=sev,
                    confidence=vr.alignment_confidence,
                    source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                    detection_method="silhouette_iou",
                    confirmed_defect=False,
                    supporting_evidence=[
                        f"silhouette_iou={vr.silhouette_iou:.3f}",
                        f"precision={vr.precision:.3f}",
                        f"recall={vr.recall:.3f}",
                        f"boundary_mean_norm={vr.boundary_distance_mean_norm:.4f}",
                    ],
                    relevant_reference_image=vr.reference_path,
                    relevant_rendered_view=vr.render_path,
                    overlay_image=vr.overlay_path,
                    view_name=vr.view,
                    recommended_correction="Review red (missing) and blue (excess) overlay regions against reference.",
                    suggested_blender_tool="sculpt_grab",
                )
            )

        for mr in vr.missing_regions[:3]:
            if mr.area_ratio >= 0.03:
                findings.append(
                    InspectionFinding(
                        category="missing_silhouette",
                        region_label=f"{vr.view.title()} View",
                        description=(
                            f"Potentially missing silhouette region in '{vr.view}' view "
                            f"(red overlay, {mr.area_ratio * 100:.1f}% of reference area)."
                        ),
                        severity=FindingSeverity.MEDIUM if mr.area_ratio < 0.08 else FindingSeverity.HIGH,
                        confidence=round(min(0.95, vr.alignment_confidence * 0.9), 3),
                        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                        detection_method="silhouette_diff_missing",
                        supporting_evidence=[f"area_ratio={mr.area_ratio:.4f}", f"bbox_norm={mr.bbox_norm}"],
                        relevant_reference_image=vr.reference_path,
                        relevant_rendered_view=vr.render_path,
                        overlay_image=vr.overlay_path,
                        view_name=vr.view,
                        bbox_2d_norm=mr.bbox_norm,
                        recommended_correction="Compare red region against reference to verify if geometry is missing or occluded.",
                        suggested_blender_tool="sculpt_draw",
                    )
                )

        for er in vr.excess_regions[:3]:
            if er.area_ratio >= 0.035:
                findings.append(
                    InspectionFinding(
                        category="excess_silhouette",
                        region_label=f"{vr.view.title()} View",
                        description=(
                            f"Potentially excessive silhouette region in '{vr.view}' view "
                            f"(blue overlay, {er.area_ratio * 100:.1f}% of reference area)."
                        ),
                        severity=FindingSeverity.LOW if er.area_ratio < 0.08 else FindingSeverity.MEDIUM,
                        confidence=round(min(0.95, vr.alignment_confidence * 0.85), 3),
                        source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                        detection_method="silhouette_diff_excess",
                        supporting_evidence=[f"area_ratio={er.area_ratio:.4f}", f"bbox_norm={er.bbox_norm}"],
                        relevant_reference_image=vr.reference_path,
                        relevant_rendered_view=vr.render_path,
                        overlay_image=vr.overlay_path,
                        view_name=vr.view,
                        bbox_2d_norm=er.bbox_norm,
                        recommended_correction="Compare blue region against reference to verify unintended protrusion or extra volume.",
                        suggested_blender_tool="sculpt_grab",
                    )
                )

    if summary.asymmetry.available and summary.asymmetry.potential_mirrored_duplication:
        findings.append(
            InspectionFinding(
                category="asymmetry_consistency",
                region_label="Left / Right Symmetry",
                description=summary.asymmetry.summary,
                severity=FindingSeverity.HIGH,
                confidence=0.72,
                source_type=FindingSourceType.QUANTITATIVE_REFERENCE,
                detection_method="left_right_silhouette_asymmetry",
                supporting_evidence=[
                    f"ref_lr_asymmetry={summary.asymmetry.ref_lr_asymmetry_score}",
                    f"render_lr_asymmetry={summary.asymmetry.render_lr_asymmetry_score}",
                ],
                recommended_correction="Verify whether a one-sided feature was duplicated symmetrically during generation.",
                suggested_blender_tool="separate_components",
            )
        )
    return findings
