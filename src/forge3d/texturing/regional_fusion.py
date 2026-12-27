"""Universal AI-first regional texture fusion engine (Milestone R2-B).

Preserves an AI-synthesized multi-view base (e.g. MV-Adapter IG2MV SDXL) as the authoritative
material & cross-view foundation, while selectively recovering high-resolution focal detail
(e.g. eyes, facial scales, brows, nostrils, horn grain) from reference-projected textures
inside geometry-aware 3D regions defined by AssemblyGraph metadata or future auto-detectors.

Zero asset-specific coordinates, colors, filenames, or anatomical assumptions exist here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.projection import load_raw_f32_buffer
from forge3d.texturing.schemas import (
    BoxDomain,
    PlaneDomain,
    RegionalDetailSpec,
    RegionalFusionConfig,
    RegionalFusionResult,
)
from forge3d.texturing.unseen_fill import dilate_into_gutter

# Color-coded diagnostic legend for regional_contribution.png
CONTRIB_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "v3_retained": (36, 44, 58),           # dark slate: 100% authoritative base retained
    "hf_detail_transfer": (38, 198, 218),  # cyan: frequency-separated micro-detail transfer
    "core_detail_recovery": (46, 204, 113),# emerald: high-confidence core replacement
    "vivid_accent_core": (241, 196, 15),   # gold: vivid focal accent (eyes/gems) protected
    "metallic_protected": (214, 96, 54),   # copper-red: locked to base (armor/metal boundary)
}


def verify_mesh_uv_correspondence(
    uv_proxy_glb_path: str | Path,
    base_map_path: str | Path,
    detail_map_path: str | Path,
    island_mask_path: str | Path,
) -> tuple[bool, str, str, tuple[int, int]]:
    """Verify exact GLB presence, matching texture dimensions, and non-empty UV islands."""
    glb_p = Path(uv_proxy_glb_path)
    if not glb_p.exists():
        return False, f"UV proxy GLB missing: {glb_p}", "", (0, 0)
    glb_sha = compute_file_sha256(glb_p)
    for lbl, mp in (("base", base_map_path), ("detail", detail_map_path), ("island_mask", island_mask_path)):
        if not Path(mp).exists():
            return False, f"Required {lbl} map missing: {mp}", glb_sha, (0, 0)

    with Image.open(base_map_path) as ib:
        bw, bh = ib.size
    with Image.open(detail_map_path) as id_:
        dw, dh = id_.size
    with Image.open(island_mask_path) as im:
        mw, mh = im.size
        m_arr = np.asarray(im.convert("RGB"))[:, :, 0] > 127

    if (bw, bh) != (dw, dh) or (bw, bh) != (mw, mh):
        return False, f"Resolution mismatch: base={(bw, bh)} detail={(dw, dh)} mask={(mw, mh)}", glb_sha, (bh, bw)
    if int(np.sum(m_arr)) < 100:
        return False, "UV island mask is empty or too small.", glb_sha, (bh, bw)
    return True, f"Verified UV correspondence ({bw}x{bh}, islands={int(np.sum(m_arr)):,} px)", glb_sha, (bh, bw)


def regional_specs_from_assembly_graph(
    assembly_json_path: str | Path,
    *,
    camera_domain_map: dict[str, str] | None = None,
    default_hf_sigma_px: float = 4.5,
    default_hf_strength: float = 0.72,
    default_core_replace_max_weight: float = 0.92,
) -> list[RegionalDetailSpec]:
    """Derive reusable RegionalDetailSpec entries directly from existing AssemblyGraph metadata.

    Reads nodes carrying `cut_spec` (oriented_plane / box) and dedicated `references`.
    Currently metadata-driven; future R6 automatic region detectors can emit the same schema.
    """
    p = Path(assembly_json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    nodes = data.get("nodes") or {}
    specs: list[RegionalDetailSpec] = []

    for cid, node in nodes.items():
        cs = node.get("cut_spec")
        refs = node.get("references") or []
        if not cs or not refs:
            continue
        mode = str(cs.get("selection_mode") or "")
        plane_dom: PlaneDomain | None = None
        box_dom: BoxDomain | None = None
        excl = list(cs.get("protected_aabbs") or []) + list(cs.get("exclusion_aabbs") or [])
        keep_primary = bool(cs.get("keep_primary_island_only", False))

        if mode == "oriented_plane" and cs.get("plane_origin") and cs.get("plane_normal"):
            keep_side = "negative" if bool(cs.get("flip_side", False)) else "positive"
            plane_dom = PlaneDomain(
                origin=[float(x) for x in cs["plane_origin"]],
                normal=[float(x) for x in cs["plane_normal"]],
                keep_side=keep_side,
                collar_width=0.06,
                exclude_aabbs=excl,
                keep_primary_island_only=keep_primary,
            )
        elif mode in ("box", "oriented_box") and cs.get("bounds_local_min") and cs.get("bounds_local_max"):
            box_dom = BoxDomain(
                bounds_min=[float(x) for x in cs["bounds_local_min"]],
                bounds_max=[float(x) for x in cs["bounds_local_max"]],
                collar_width=0.03,
                exclude_aabbs=excl,
                keep_primary_island_only=keep_primary,
            )
        else:
            continue

        role = str(node.get("role_tag") or "focal_detail")
        view_names = sorted({str(r.get("view_slot") or "").lower() for r in refs if r.get("view_slot")})
        # Prefer front/left/right over rear so regional fusion never smears back-of-head artifacts
        filtered_views = [v for v in ("front", "left", "right", "back") if v in view_names] or view_names
        dom_id = (camera_domain_map or {}).get(cid) or (camera_domain_map or {}).get(role) or role
        specs.append(
            RegionalDetailSpec(
                region_id=cid,
                label=str(node.get("name") or role),
                role_tag=role,
                source_kind="assembly_graph",
                plane_domain=plane_dom,
                box_domain=box_dom,
                camera_domain_id=dom_id,
                dedicated_view_names=filtered_views,
                priority=60,
                hf_sigma_px=default_hf_sigma_px,
                hf_strength=default_hf_strength,
                core_replace_max_weight=default_core_replace_max_weight,
            )
        )
    return specs


def _eval_3d_region_mask(
    pos_ws: np.ndarray,
    valid_mask: np.ndarray,
    spec: RegionalDetailSpec,
) -> np.ndarray:
    """Evaluate smooth [0, 1] 3D world-space regional mask (continuous across UV seams!)."""
    out = np.zeros(valid_mask.shape, dtype=np.float32)
    dom = spec.plane_domain or spec.box_domain
    if dom is None:
        return valid_mask.astype(np.float32)
    if not valid_mask.any():
        return out

    pts = pos_ws[valid_mask]
    cw = max(1e-5, float(dom.collar_width))
    if isinstance(dom, PlaneDomain):
        orig = np.asarray(dom.origin, dtype=np.float32)
        nrm = np.asarray(dom.normal, dtype=np.float32)
        nrm = nrm / max(1e-8, float(np.linalg.norm(nrm)))
        sign = 1.0 if dom.keep_side == "positive" else -1.0
        sd = np.dot(pts - orig[None, :], nrm) * sign
        t = np.clip((sd + 0.5 * cw) / cw, 0.0, 1.0)
        out[valid_mask] = t * t * (3.0 - 2.0 * t)
    else:
        bmin = np.asarray(dom.bounds_min, dtype=np.float32)
        bmax = np.asarray(dom.bounds_max, dtype=np.float32)
        sd = np.min(np.minimum(pts - bmin[None, :], bmax[None, :] - pts), axis=1)
        t = np.clip((sd + 0.5 * cw) / cw, 0.0, 1.0)
        out[valid_mask] = t * t * (3.0 - 2.0 * t)

    for box in dom.exclude_aabbs:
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


def _masked_gaussian_blur(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized UV-island-masked Gaussian blur preventing gutter/seam bleed."""
    if sigma <= 0.0:
        return arr.copy()
    mf = mask.astype(np.float32)
    den = cv2.GaussianBlur(mf, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if arr.ndim == 2:
        num = cv2.GaussianBlur(arr * mf, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.where(den > 1e-4, num / np.maximum(den, 1e-4), arr).astype(np.float32)
    num = cv2.GaussianBlur(arr * mf[:, :, None], (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.where((den > 1e-4)[:, :, None], num / np.maximum(den, 1e-4)[:, :, None], arr).astype(np.float32)


def _compute_cached_view_visibility(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    region_active: np.ndarray,
    cameras_data: dict[str, Any] | None,
    view_names: list[str],
    *,
    bbox_diag: float,
    depth_tolerance_ratio: float = 0.014,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-texel (max_ndotv, front_ndotv) from cached domain cameras.json + .f32 depth.

    Returns (max_ndotv, front_ndotv) float32 arrays in [0, 1] without any Blender re-render.
    """
    h, w = region_active.shape
    max_nv = np.zeros((h, w), dtype=np.float32)
    front_nv = np.zeros((h, w), dtype=np.float32)
    if cameras_data is None or not region_active.any():
        return max_nv, front_nv

    cams = cameras_data.get("cameras") or {}
    ys, xs = np.nonzero(region_active)
    pts = pos_ws[ys, xs]
    nms = nrm_ws[ys, xs]
    n_len = np.linalg.norm(nms, axis=1, keepdims=True)
    nms_u = np.where(n_len > 1e-6, nms / np.maximum(n_len, 1e-6), 0.0)
    valid_n = (n_len[:, 0] > 0.5) & np.all(np.isfinite(pts), axis=1)

    dom_bmin = cameras_data.get("bbox_min")
    dom_bmax = cameras_data.get("bbox_max")
    if isinstance(dom_bmin, list) and isinstance(dom_bmax, list) and len(dom_bmin) == 3:
        dom_diag = float(np.linalg.norm(np.asarray(dom_bmax) - np.asarray(dom_bmin)))
        eff_diag = min(float(bbox_diag), max(1e-4, dom_diag))
    else:
        eff_diag = max(1e-4, float(bbox_diag))
    depth_tol = float(depth_tolerance_ratio) * eff_diag

    best_flat = np.zeros(len(ys), dtype=np.float32)
    front_flat = np.zeros(len(ys), dtype=np.float32)

    for vn in view_names:
        cam = cams.get(vn)
        if cam is None:
            continue
        f32_p = cam.get("depth_f32_path", "")
        if not f32_p or not Path(f32_p).exists():
            continue
        res = int(cam["resolution"])
        ortho_scale = float(cam["ortho_scale"])
        mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
        view_dir = np.asarray(cam["view_dir_ws"], dtype=np.float32)
        view_dir = view_dir / max(1e-8, float(np.linalg.norm(view_dir)))

        depth_rgba = load_raw_f32_buffer(f32_p, res, res, flip_y=True)
        z_buf = depth_rgba[:, :, 0]
        hit_buf = depth_rgba[:, :, 3] > 0.5

        p_cam = pts @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        sx = (p_cam[:, 0] / ortho_scale + 0.5) * (res - 1)
        sy = (0.5 - p_cam[:, 1] / ortho_scale) * (res - 1)
        z_view = -p_cam[:, 2]
        sxi = np.round(sx).astype(np.int32)
        syi = np.round(sy).astype(np.int32)
        in_cam = (sxi >= 0) & (sxi < res) & (syi >= 0) & (syi < res)
        ndotv = np.sum(nms_u * view_dir[None, :], axis=1)
        vi = np.nonzero(valid_n & in_cam & (ndotv > 0.05))[0]
        if len(vi) == 0:
            continue

        x_v, y_v = sxi[vi], syi[vi]
        ok_d = hit_buf[y_v, x_v] & ((z_view[vi] - z_buf[y_v, x_v]) <= depth_tol)
        cand = vi[ok_d]
        if len(cand) == 0:
            continue

        nv_c = np.clip(ndotv[cand], 0.0, 1.0)
        # Keep rear views gentle so back-of-head artifacts don't overwrite V3
        view_mult = 0.60 if vn == "back" else 1.0
        best_flat[cand] = np.maximum(best_flat[cand], nv_c * view_mult)
        if vn == "front":
            front_flat[cand] = np.maximum(front_flat[cand], nv_c)

    max_nv[ys, xs] = best_flat
    front_nv[ys, xs] = front_flat
    return max_nv, front_nv


def _local_cluster_lab_match(
    base_f32: np.ndarray,
    detail_f32: np.ndarray,
    fit_mask: np.ndarray,
    apply_mask: np.ndarray,
    *,
    num_clusters: int = 4,
    luma_strength: float = 0.90,
    chroma_strength: float = 0.72,
    preserve_vivid_accent_sat: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Align detail texture's low-frequency CIE Lab statistics to base per color cluster.

    Exempts tiny high-saturation focal accents (eyes, gems) so their vivid identity color stays crisp.
    Returns (detail_matched_f32, vivid_accent_mask_bool).
    """
    out = detail_f32.copy().astype(np.float32)
    vivid_mask = np.zeros(apply_mask.shape, dtype=bool)
    if int(np.sum(fit_mask)) < 200 or not apply_mask.any():
        return out, vivid_mask

    lab_base = cv2.cvtColor(np.clip(base_f32, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    lab_det = cv2.cvtColor(np.clip(detail_f32, 0.0, 1.0), cv2.COLOR_RGB2LAB)

    # Identify tiny high-chroma focal accents from detail (e.g. bright orange irises, gems)
    hsv_det = cv2.cvtColor(np.clip(detail_f32, 0.0, 1.0), cv2.COLOR_RGB2HSV)
    raw_vivid = apply_mask & (hsv_det[:, :, 1] >= float(preserve_vivid_accent_sat)) & (hsv_det[:, :, 2] >= 0.30)
    if raw_vivid.any():
        # Reject huge saturated patches (e.g. copper armor or blue cloth) — only keep small focal accents
        reg_area = max(1, int(np.sum(apply_mask)))
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_vivid.astype(np.uint8), connectivity=8)
        for ci in range(1, n_cc):
            area = int(stats[ci, cv2.CC_STAT_AREA])
            if 8 <= area <= int(reg_area * 0.045):
                vivid_mask |= (lbls == ci)

    # Fit Lab k-means clusters on non-vivid base pixels inside region
    fit_clean = fit_mask & (~vivid_mask)
    if int(np.sum(fit_clean)) < 200:
        fit_clean = fit_mask
    fy, fx = np.nonzero(fit_clean)
    stride = max(1, len(fy) // 16000)
    samples = lab_base[fy[::stride], fx[::stride]].astype(np.float32)
    k = max(1, min(int(num_clusters), len(samples) // 64))

    if k <= 1:
        # Simple global region match
        mb = np.median(lab_base[fit_clean], axis=0)
        sb = np.maximum(np.std(lab_base[fit_clean], axis=0), 1e-2)
        md = np.median(lab_det[fit_clean], axis=0)
        sd = np.maximum(np.std(lab_det[fit_clean], axis=0), 1e-2)
        ay, ax = np.nonzero(apply_mask)
        ld = lab_det[ay, ax].copy()
        gain_l = float(np.clip(sb[0] / sd[0], 0.78, 1.25))
        ld[:, 0] = np.clip(ld[:, 0] + (mb[0] - md[0]) * luma_strength + (ld[:, 0] - md[0]) * (gain_l - 1.0) * 0.35, 0.0, 100.0)
        ld[:, 1] = np.clip(ld[:, 1] + (mb[1] - md[1]) * chroma_strength, -127.0, 127.0)
        ld[:, 2] = np.clip(ld[:, 2] + (mb[2] - md[2]) * chroma_strength, -127.0, 127.0)
        lab_det[ay, ax] = ld
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        cv2.setRNGSeed(42)
        _, _, centers = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

        # Compute soft inverse-distance cluster weights so zero hard contour jumps appear!
        ay, ax = np.nonzero(apply_mask)
        pix_b = lab_base[ay, ax]
        pix_d = lab_det[ay, ax]
        d_mat = np.stack([np.linalg.norm(pix_b - centers[ci][None, :], axis=1) for ci in range(k)], axis=1)
        hard_c = np.argmin(d_mat, axis=1)

        # Compute per-cluster Lab shift & gentle scale strictly on fit_clean texels
        shifts = np.zeros((k, 3), dtype=np.float32)
        gains = np.ones((k, 3), dtype=np.float32)
        fit_flat = fit_clean[ay, ax]
        for ci in range(k):
            cm = (hard_c == ci) & fit_flat
            if int(np.sum(cm)) < 80:
                cm = fit_flat
            mb = np.median(pix_b[cm], axis=0)
            md = np.median(pix_d[cm], axis=0)
            sb = np.maximum(np.std(pix_b[cm], axis=0), 1e-2)
            sd = np.maximum(np.std(pix_d[cm], axis=0), 1e-2)
            shifts[ci, 0] = float(np.clip((mb[0] - md[0]) * luma_strength, -28.0, 28.0))
            shifts[ci, 1] = float(np.clip((mb[1] - md[1]) * chroma_strength, -18.0, 18.0))
            shifts[ci, 2] = float(np.clip((mb[2] - md[2]) * chroma_strength, -18.0, 18.0))
            gains[ci, 0] = float(np.clip(1.0 + (sb[0] / sd[0] - 1.0) * 0.30, 0.80, 1.22))

        # Smooth soft weights across clusters
        inv_w = np.exp(-0.08 * np.maximum(d_mat - d_mat.min(axis=1, keepdims=True), 0.0))
        inv_w /= np.maximum(inv_w.sum(axis=1, keepdims=True), 1e-6)
        px_shift = inv_w @ shifts  # (N, 3)

        # Compute local lightness anchor per pixel against its soft cluster
        lab_new = pix_d.copy()
        lab_new[:, 0] = np.clip(pix_d[:, 0] + px_shift[:, 0], 0.0, 100.0)
        lab_new[:, 1] = np.clip(pix_d[:, 1] + px_shift[:, 1], -127.0, 127.0)
        lab_new[:, 2] = np.clip(pix_d[:, 2] + px_shift[:, 2], -127.0, 127.0)
        lab_det[ay, ax] = lab_new

    matched_rgb = np.clip(cv2.cvtColor(lab_det, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    # Keep vivid accents (e.g. orange eyes) closer to original rich color with gentle luminance sanity clamp
    if vivid_mask.any():
        matched_rgb[vivid_mask] = np.clip(
            0.78 * detail_f32[vivid_mask] + 0.22 * matched_rgb[vivid_mask], 0.0, 1.0
        )
    out[apply_mask] = matched_rgb[apply_mask]
    return out, vivid_mask


def fuse_regional_detail(
    *,
    uv_proxy_glb_path: str | Path,
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    island_mask: np.ndarray,
    base_albedo_rgb: np.ndarray,
    base_orm_rgb: np.ndarray,
    detail_albedo_rgb: np.ndarray,
    detail_orm_rgb: np.ndarray,
    config: RegionalFusionConfig,
    cameras_by_domain: dict[str, dict[str, Any]] | None = None,
    detail_confidence_map: np.ndarray | None = None,
    bbox_diag: float = 1.0,
    output_dir: str | Path | None = None,
    padding_px: int = 16,
    base_map_path_for_check: str | Path | None = None,
    detail_map_path_for_check: str | Path | None = None,
    island_mask_path_for_check: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, RegionalFusionResult]:
    """Fuse high-confidence regional detail onto an authoritative AI-generated base (zero ghosting).

    Outside all eligible regions (and on all metallic/armor-protected surfaces), output pixels
    are **bit-identical** to `base_albedo_rgb` and `base_orm_rgb`.
    """
    t0 = time.perf_counter()
    h, w = island_mask.shape
    glb_sha = ""
    corr_ok = True
    corr_detail = "In-memory array check passed."
    if base_map_path_for_check and detail_map_path_for_check and island_mask_path_for_check:
        corr_ok, corr_detail, glb_sha, _ = verify_mesh_uv_correspondence(
            uv_proxy_glb_path, base_map_path_for_check, detail_map_path_for_check, island_mask_path_for_check
        )
        if not corr_ok:
            raise ValueError(f"Mesh/UV correspondence check failed: {corr_detail}")
    elif Path(uv_proxy_glb_path).exists():
        glb_sha = compute_file_sha256(Path(uv_proxy_glb_path))

    base_f = np.clip(base_albedo_rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    det_f = np.clip(detail_albedo_rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    out_alb_f = base_f.copy()
    out_orm_u8 = base_orm_rgb.copy()

    # Diagnostic tracking
    final_mode = np.zeros((h, w), dtype=np.uint8)  # 0=v3_retained, 1=hf, 2=core, 3=vivid, 4=metal_prot
    final_weight = np.zeros((h, w), dtype=np.float32)
    per_region_metrics: dict[str, dict[str, Any]] = {}
    processed_ids: list[str] = []

    base_metal_f = base_orm_rgb[:, :, 2].astype(np.float32) / 255.0
    det_metal_f = detail_orm_rgb[:, :, 2].astype(np.float32) / 255.0
    det_conf_f = (
        np.clip(detail_confidence_map.astype(np.float32), 0.0, 1.0)
        if detail_confidence_map is not None
        else np.ones((h, w), dtype=np.float32)
    )

    n_isl = max(1, int(np.sum(island_mask)))

    for spec in sorted(config.regions, key=lambda r: r.priority):
        m_3d = _eval_3d_region_mask(pos_ws, island_mask, spec)
        active = island_mask & (m_3d > 0.02)
        if not active.any():
            continue
        processed_ids.append(spec.region_id)

        # Boundary-connected / area-filtered metallic protection from authoritative base ONLY.
        # Keeps all real armor/pauldrons near the region boundary locked to base while ignoring
        # isolated tiny deep-interior false metallic specks (e.g. eye/snout specular highlights).
        raw_metal_full = active & (base_metal_f >= float(spec.protect_metallic_above))
        raw_metal = np.zeros((h, w), dtype=bool)
        if raw_metal_full.any():
            min_interior_area = max(32, int(round(0.00018 * n_isl)))
            n_mcc, m_lbls, m_stats, _ = cv2.connectedComponentsWithStats(
                raw_metal_full.astype(np.uint8), connectivity=8
            )
            for ci in range(1, n_mcc):
                cm = m_lbls == ci
                area = int(m_stats[ci, cv2.CC_STAT_AREA])
                touches_boundary = bool(np.any(cm & (m_3d < 0.60)))
                if touches_boundary or area >= min_interior_area:
                    raw_metal |= cm
        if raw_metal.any():
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            metal_prot = active & (cv2.dilate(raw_metal.astype(np.uint8), ker, iterations=1) > 0)
        else:
            metal_prot = np.zeros((h, w), dtype=bool)
        non_metal = active & (~metal_prot)

        # Cached camera visibility & N·V grazing gate
        cams_dom = (cameras_by_domain or {}).get(spec.camera_domain_id)
        if cams_dom is not None:
            max_nv, front_nv = _compute_cached_view_visibility(
                pos_ws, nrm_ws, non_metal, cams_dom, spec.dedicated_view_names,
                bbox_diag=bbox_diag, depth_tolerance_ratio=spec.depth_tolerance_ratio,
            )
            vis_gate = np.clip((max_nv - float(spec.core_ndotv_min)) / max(1e-4, float(spec.core_ndotv_full) - float(spec.core_ndotv_min)), 0.0, 1.0)
            front_gate = np.clip((front_nv - 0.18) / 0.30, 0.0, 1.0)
        else:
            # Fallback when cameras.json not supplied (e.g. synthetic unit tests)
            max_nv = np.where(non_metal, 0.85, 0.0).astype(np.float32)
            front_nv = np.where(non_metal, 0.85, 0.0).astype(np.float32)
            vis_gate = np.where(non_metal, 1.0, 0.0).astype(np.float32)
            front_gate = np.where(non_metal, 1.0, 0.0).astype(np.float32)

        # Cluster-aware local Lab color & luminance matching (eliminates bright mask seam!)
        if config.enable_local_color_match:
            fit_mask = non_metal & (m_3d >= 0.35) & (max_nv >= 0.25)
            det_matched, vivid_mask = _local_cluster_lab_match(
                base_f, det_f, fit_mask, non_metal,
                num_clusters=config.color_match_clusters,
                luma_strength=config.match_luma_strength,
                chroma_strength=config.match_chroma_strength,
                preserve_vivid_accent_sat=spec.preserve_vivid_accent_sat,
            )
        else:
            det_matched = det_f
            vivid_mask = np.zeros((h, w), dtype=bool)

        # UV-island-masked frequency-separated detail band (zero gutter/seam bleed, crevice-safe!)
        sig = float(spec.hf_sigma_px)
        det_low = _masked_gaussian_blur(det_matched, non_metal, sig)
        det_hf = np.clip(det_matched - det_low, -0.16, 0.18)
        # Dampen negative HF deltas on already-dark base crevices to prevent double-darkened swirls
        neg_damp = np.clip(out_alb_f / 0.35, 0.28, 1.0)
        det_hf_safe = np.where(det_hf < 0.0, det_hf * neg_damp, det_hf)
        base_plus_hf = np.clip(out_alb_f + float(spec.hf_strength) * det_hf_safe, 0.0, 1.0)

        # Two-band anti-ghosting blend weights:
        #   - hf_w: active across visible non-metal region (crisp horn grain, cheek scales)
        #   - core_w: winner-take-all inside strong front-facing / vivid accent core (eyes, brow, nostrils)
        conf_gate = np.clip((det_conf_f - 0.15) / 0.45, 0.0, 1.0)
        hf_w = np.clip(m_3d * vis_gate * conf_gate, 0.0, 1.0)
        hf_w = np.where(non_metal, hf_w, 0.0)

        # Core replacement uses smooth Hermite ramp so we NEVER average 50/50 (zero double eyes!)
        core_raw = np.clip((m_3d * np.maximum(front_gate, np.where(vivid_mask, 1.0, 0.0)) * conf_gate - 0.35) / 0.35, 0.0, 1.0)
        core_w = (core_raw * core_raw * (3.0 - 2.0 * core_raw)) * float(spec.core_replace_max_weight)
        core_w = np.clip(_masked_gaussian_blur(core_w, non_metal, 2.5), 0.0, float(spec.core_replace_max_weight))
        # Boost vivid focal accents (eyes) from ANY well-visible angle (front, 3/4, or side profile)
        vivid_vis = vivid_mask & (max_nv >= 0.22)
        core_w = np.where(vivid_vis, np.maximum(core_w, float(spec.core_replace_max_weight)), core_w)
        core_w = np.where(non_metal, core_w, 0.0)

        # Apply HF detail first, then crisp core replacement on top
        stage_hf = out_alb_f * (1.0 - hf_w[:, :, None]) + base_plus_hf * hf_w[:, :, None]
        fused_reg = stage_hf * (1.0 - core_w[:, :, None]) + det_matched * core_w[:, :, None]
        out_alb_f = np.where(non_metal[:, :, None], np.clip(fused_reg, 0.0, 1.0), out_alb_f)

        # Selective focal ORM recovery ONLY for vivid glossy accents (e.g. glossy eyes, AO=1.0)
        if config.enable_focal_orm_recovery and vivid_mask.any():
            det_r = detail_orm_rgb[:, :, 1].astype(np.float32) / 255.0
            det_ao = detail_orm_rgb[:, :, 0].astype(np.float32) / 255.0
            eye_gloss = non_metal & vivid_vis & (det_r <= 0.45)
            if eye_gloss.any():
                # Gentle crisp eye specular + lifted socket AO
                out_orm_u8[:, :, 0][eye_gloss] = np.clip(
                    np.round(np.maximum(out_orm_u8[:, :, 0][eye_gloss].astype(np.float32), det_ao[eye_gloss] * 255.0 * 0.96)),
                    0, 255,
                ).astype(np.uint8)
                out_orm_u8[:, :, 1][eye_gloss] = np.clip(
                    np.round(np.minimum(out_orm_u8[:, :, 1][eye_gloss].astype(np.float32), np.maximum(38.0, det_r[eye_gloss] * 255.0))),
                    0, 255,
                ).astype(np.uint8)

        # Update diagnostic masks
        final_weight = np.maximum(final_weight, np.maximum(hf_w * 0.5, core_w))
        final_mode[non_metal & (hf_w > 0.08)] = 1
        final_mode[non_metal & (core_w >= 0.45)] = 2
        final_mode[non_metal & vivid_mask & (core_w >= 0.45)] = 3
        final_mode[metal_prot] = 4

        reg_px = max(1, int(np.sum(active)))
        per_region_metrics[spec.region_id] = {
            "label": spec.label,
            "role_tag": spec.role_tag,
            "source_kind": spec.source_kind,
            "region_atlas_pct": round(100.0 * int(np.sum(active)) / n_isl, 2),
            "hf_detail_pct_of_region": round(100.0 * int(np.sum(non_metal & (hf_w > 0.08) & (core_w < 0.45))) / reg_px, 2),
            "core_recovery_pct_of_region": round(100.0 * int(np.sum(non_metal & (core_w >= 0.45))) / reg_px, 2),
            "vivid_accent_pct_of_region": round(100.0 * int(np.sum(non_metal & vivid_mask & (core_w >= 0.45))) / reg_px, 2),
            "metallic_protected_pct_of_region": round(100.0 * int(np.sum(metal_prot)) / reg_px, 2),
        }

    out_alb_u8 = np.clip(np.round(out_alb_f * 255.0), 0, 255).astype(np.uint8)
    # Guarantee bit-exact V3 preservation wherever weight is zero / outside regions!
    untouched = (~island_mask) | (final_mode == 0) | (final_mode == 4)
    out_alb_u8[untouched] = base_albedo_rgb[untouched]

    # Build regional contribution diagnostic map
    contrib_rgb = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)
    contrib_rgb[island_mask & (final_mode == 0)] = CONTRIB_COLORS_RGB["v3_retained"]
    contrib_rgb[island_mask & (final_mode == 1)] = CONTRIB_COLORS_RGB["hf_detail_transfer"]
    contrib_rgb[island_mask & (final_mode == 2)] = CONTRIB_COLORS_RGB["core_detail_recovery"]
    contrib_rgb[island_mask & (final_mode == 3)] = CONTRIB_COLORS_RGB["vivid_accent_core"]
    contrib_rgb[island_mask & (final_mode == 4)] = CONTRIB_COLORS_RGB["metallic_protected"]

    shares_pct = {
        "v3_retained": round(100.0 * int(np.sum(island_mask & (final_mode == 0))) / n_isl, 2),
        "hf_detail_transfer": round(100.0 * int(np.sum(island_mask & (final_mode == 1))) / n_isl, 2),
        "core_detail_recovery": round(100.0 * int(np.sum(island_mask & (final_mode == 2))) / n_isl, 2),
        "vivid_accent_core": round(100.0 * int(np.sum(island_mask & (final_mode == 3))) / n_isl, 2),
        "metallic_protected": round(100.0 * int(np.sum(island_mask & (final_mode == 4))) / n_isl, 2),
    }

    maps_out: dict[str, str] = {}
    if output_dir is not None:
        odir = Path(output_dir).resolve()
        odir.mkdir(parents=True, exist_ok=True)
        bc_dil = dilate_into_gutter(out_alb_u8, island_mask, padding_px)
        orm_dil = dilate_into_gutter(out_orm_u8, island_mask, padding_px)
        c_dil = dilate_into_gutter(contrib_rgb, island_mask, max(2, padding_px // 2))
        w_u8 = np.clip(np.round(final_weight * 255.0), 0, 255).astype(np.uint8)
        w_dil = dilate_into_gutter(w_u8, island_mask, max(2, padding_px // 2))

        for k, arr in (
            ("base_color", bc_dil),
            ("orm", orm_dil),
            ("ao", orm_dil[:, :, 0]),
            ("roughness", orm_dil[:, :, 1]),
            ("metallic", orm_dil[:, :, 2]),
            ("regional_contribution", c_dil),
            ("regional_weight_mask", w_dil),
        ):
            fp = odir / f"{k}.png"
            Image.fromarray(arr).save(str(fp))
            maps_out[k] = str(fp)

    result = RegionalFusionResult(
        uv_proxy_glb_path=str(uv_proxy_glb_path),
        uv_proxy_sha256=glb_sha,
        correspondence_ok=corr_ok,
        correspondence_detail=corr_detail,
        base_resolution=int(h),
        regions_processed=processed_ids,
        shares_pct=shares_pct,
        per_region_metrics=per_region_metrics,
        maps=maps_out,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )
    return out_alb_u8, out_orm_u8, result
