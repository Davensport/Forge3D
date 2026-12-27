"""Layered, provenance-tracked unseen-surface completion & resolution-aware UV gutter dilation.

Zero SciPy dependency (uses fast pure-NumPy 3D voxel spatial hashes + OpenCV inpainting).
Strictly distinguishes:
  0 = unresolved
  1 = observed_dedicated
  2 = observed_global
  3 = blended_multiview
  4 = inferred_symmetry (asymmetry-guarded bilateral mirror)
  5 = inferred_zone_propagation (zone-constrained pull-push + Telea inpaint + micro-detail)
  6 = procedural_material (synthesized procedural interior/fallback, e.g. chest interior wood)
"""

from __future__ import annotations

import cv2
import numpy as np

from forge3d.texturing.schemas import MaterialZoneConfig, TexturingCoverageMetrics


def dilate_into_gutter(
    img: np.ndarray,
    valid_mask: np.ndarray,
    padding_px: int,
) -> np.ndarray:
    """Iteratively dilate valid UV island texels outward into gutters to eliminate mipmap black seams."""
    if padding_px <= 0 or not valid_mask.any():
        return img.copy()
    out = img.copy()
    cur_mask = valid_mask.copy()
    is_3d = out.ndim == 3
    kernel = np.ones((3, 3), dtype=np.float32)

    for _ in range(int(padding_px)):
        m_u8 = cur_mask.astype(np.uint8)
        dil = cv2.dilate(m_u8, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
        ring = dil & (~cur_mask)
        if not ring.any():
            break
        w_sum = cv2.filter2D(m_u8.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
        w_safe = np.maximum(w_sum, 1e-6)
        if is_3d:
            for ch in range(out.shape[2]):
                ch_f = out[:, :, ch].astype(np.float32) * m_u8.astype(np.float32)
                avg = cv2.filter2D(ch_f, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT) / w_safe
                if out.dtype == np.uint8:
                    out[:, :, ch][ring] = np.clip(np.round(avg[ring]), 0, 255).astype(np.uint8)
                else:
                    out[:, :, ch][ring] = avg[ring].astype(out.dtype)
        else:
            ch_f = out.astype(np.float32) * m_u8.astype(np.float32)
            avg = cv2.filter2D(ch_f, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT) / w_safe
            if out.dtype == np.uint8:
                out[ring] = np.clip(np.round(avg[ring]), 0, 255).astype(np.uint8)
            else:
                out[ring] = avg[ring].astype(out.dtype)
        cur_mask = dil
    return out


def _asymmetry_safe_symmetry_fill(
    albedo_f32: np.ndarray,
    obs_mask: np.ndarray,
    island_mask: np.ndarray,
    pos_ws: np.ndarray,
    *,
    bbox_diag: float,
    max_lab_de: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Mirror observed texels across X=0 ONLY in neighborhoods verified bilaterally symmetric.

    Returns (updated_albedo_f32, filled_by_symmetry_mask, blocked_asymmetric_voxels).
    """
    out = albedo_f32.copy()
    sym_filled = np.zeros(island_mask.shape, dtype=bool)
    unseen = island_mask & (~obs_mask)
    if not unseen.any() or not obs_mask.any():
        return out, sym_filled, 0

    valid_p_obs = obs_mask & np.all(np.isfinite(pos_ws), axis=2)
    valid_p_un = unseen & np.all(np.isfinite(pos_ws), axis=2)
    if not valid_p_obs.any() or not valid_p_un.any():
        return out, sym_filled, 0

    # Quantized 3D voxel spatial hash (fast O(N) pure-NumPy nearest-voxel lookup)
    cell_fine = max(1e-4, float(bbox_diag) * 0.008)
    cell_guard = max(1e-4, float(bbox_diag) * 0.055)

    def _vox_keys(pts: np.ndarray, cell: float) -> np.ndarray:
        q = np.floor(pts / cell).astype(np.int64)
        # Pack (qx, qy, qz) into unique 64-bit hash key (bounded offsets ±500k)
        return ((q[:, 0] + 524288) << 40) | ((q[:, 1] + 524288) << 20) | (q[:, 2] + 524288)

    oy, ox = np.nonzero(valid_p_obs)
    op = pos_ws[oy, ox]
    orgb = albedo_f32[oy, ox]
    olab = cv2.cvtColor(orgb[None, :, :], cv2.COLOR_RGB2LAB)[0]

    # Build coarse asymmetry guard table: compare observed color at key(P) vs key(mirror(P))
    ok_g = _vox_keys(op, cell_guard)
    op_mir = op.copy()
    op_mir[:, 0] = -op_mir[:, 0]
    ok_gm = _vox_keys(op_mir, cell_guard)

    # Aggregate mean Lab per coarse voxel via np.unique
    u_g, inv_g, cnt_g = np.unique(ok_g, return_inverse=True, return_counts=True)
    sum_L = np.bincount(inv_g, weights=olab[:, 0], minlength=len(u_g))
    sum_a = np.bincount(inv_g, weights=olab[:, 1], minlength=len(u_g))
    sum_b = np.bincount(inv_g, weights=olab[:, 2], minlength=len(u_g))
    mean_lab_g = np.stack([sum_L / cnt_g, sum_a / cnt_g, sum_b / cnt_g], axis=1)

    idx_m = np.searchsorted(u_g, ok_gm)
    in_bounds_m = idx_m < len(u_g)
    idx_m_safe = np.clip(idx_m, 0, len(u_g) - 1)
    matched_m = in_bounds_m & (u_g[idx_m_safe] == ok_gm)
    # Mark coarse voxel AND its 1-voxel 3D neighborhood asymmetric if paired bilateral Lab ΔE exceeds threshold
    # (ensures an unobserved hole completely enclosed inside an asymmetric region is still protected!)
    asym_vox: set[int] = set()
    if matched_m.any():
        de_g = np.linalg.norm(mean_lab_g[inv_g[matched_m]] - mean_lab_g[idx_m_safe[matched_m]], axis=1)
        bad_pts = np.floor(op[matched_m][de_g > float(max_lab_de)] / cell_guard).astype(np.int64)
        bad_unique = np.unique(bad_pts, axis=0)
        for qx, qy, qz in bad_unique.tolist():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        key = ((qx + dx + 524288) << 40) | ((qy + dy + 524288) << 20) | (qz + dz + 524288)
                        asym_vox.add(int(key))
    blocked_count = len(asym_vox)

    # Build fine voxel table for color lookup (mean RGB per fine cell)
    ok_f = _vox_keys(op, cell_fine)
    u_f, inv_f, cnt_f = np.unique(ok_f, return_inverse=True, return_counts=True)
    mean_rgb_f = np.stack([
        np.bincount(inv_f, weights=orgb[:, 0], minlength=len(u_f)) / cnt_f,
        np.bincount(inv_f, weights=orgb[:, 1], minlength=len(u_f)) / cnt_f,
        np.bincount(inv_f, weights=orgb[:, 2], minlength=len(u_f)) / cnt_f,
    ], axis=1).astype(np.float32)

    # Query unseen texels' mirrored positions
    uy, ux = np.nonzero(valid_p_un)
    up_mir = pos_ws[uy, ux].copy()
    up_mir[:, 0] = -up_mir[:, 0]
    uk_f = _vox_keys(up_mir, cell_fine)
    uk_gm = _vox_keys(up_mir, cell_guard)
    uk_g = _vox_keys(pos_ws[uy, ux], cell_guard)

    # Lookup fine mirrored voxel
    fi = np.searchsorted(u_f, uk_f)
    fi_safe = np.clip(fi, 0, len(u_f) - 1)
    hit_f = (fi < len(u_f)) & (u_f[fi_safe] == uk_f)

    if asym_vox:
        asym_arr = np.fromiter(asym_vox, dtype=np.int64, count=len(asym_vox))
        asym_arr.sort()
        # Reject if either side coarse voxel was flagged asymmetric
        ai1 = np.searchsorted(asym_arr, uk_gm)
        ai1_hit = (ai1 < len(asym_arr)) & (asym_arr[np.clip(ai1, 0, len(asym_arr) - 1)] == uk_gm)
        ai2 = np.searchsorted(asym_arr, uk_g)
        ai2_hit = (ai2 < len(asym_arr)) & (asym_arr[np.clip(ai2, 0, len(asym_arr) - 1)] == uk_g)
        hit_f &= ~(ai1_hit | ai2_hit)

    if hit_f.any():
        hy, hx = uy[hit_f], ux[hit_f]
        out[hy, hx] = mean_rgb_f[fi_safe[hit_f]]
        sym_filled[hy, hx] = True

    return out, sym_filled, blocked_count


def _synthesize_procedural_wood(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    target_mask: np.ndarray,
    base_rgb: tuple[float, float, float],
    *,
    ao_map: np.ndarray | None = None,
    bbox_diag: float = 1.0,
) -> np.ndarray:
    """Deterministic 3D triplanar procedural timber planks & grain (for unreferenced wood interiors)."""
    h, w = target_mask.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    if not target_mask.any():
        return out

    pts = pos_ws[target_mask].astype(np.float32) / max(1e-4, float(bbox_diag))
    nms = np.abs(nrm_ws[target_mask].astype(np.float32))
    # Triplanar dominant axis so grain aligns naturally along walls, bottom floor & lid underside
    use_xy = nms[:, 2] >= np.maximum(nms[:, 0], nms[:, 1])
    use_xz = (~use_xy) & (nms[:, 1] >= nms[:, 0])
    u = np.where(use_xy, pts[:, 0], np.where(use_xz, pts[:, 0], pts[:, 1]))
    v = np.where(use_xy, pts[:, 1], pts[:, 2])

    # Plank seams + subtle per-plank warm tone shift + organic wood grain rings
    plank_freq = 7.5
    plank_idx = np.floor(v * plank_freq)
    plank_frac = (v * plank_freq) - plank_idx
    seam = np.exp(-((np.minimum(plank_frac, 1.0 - plank_frac)) / 0.032) ** 2)
    plank_var = np.sin(plank_idx * 12.9898 + 4.1414) * 0.5 + 0.5

    warp = 0.25 * np.sin(u * 14.0 + plank_idx * 2.1) + 0.12 * np.cos(u * 31.0 - v * 9.0)
    grain_phase = (v * 68.0 + warp * 8.0 + u * 2.2)
    grain = 0.5 + 0.5 * np.sin(grain_phase + 0.45 * np.sin(grain_phase * 2.3))
    fine = 0.5 + 0.5 * np.sin(u * 180.0 + v * 45.0)

    tone = 0.72 + 0.24 * grain + 0.06 * fine + (plank_var - 0.5) * 0.14
    tone *= (1.0 - 0.58 * seam)
    # Interior wood is slightly darker and warmer than weathered exterior planks
    br, bg, bb = base_rgb
    col = np.stack([br * tone * 0.94, bg * tone * 0.86, bb * tone * 0.74], axis=1)
    if ao_map is not None:
        ao_v = np.clip(ao_map[target_mask], 0.35, 1.0)
        col *= (0.58 + 0.42 * ao_v)[:, None]
    out[target_mask] = np.clip(col, 0.0, 1.0)
    return out


def _pull_push_fill(rgb_f32: np.ndarray, valid_mask: np.ndarray, target_mask: np.ndarray) -> np.ndarray:
    """Fast multi-scale pull-push pyramid hole fill constrained to target_mask."""
    if not target_mask.any() or not valid_mask.any():
        return rgb_f32.copy()
    cur = rgb_f32.copy()
    cur_m = valid_mask.astype(np.float32)

    # Build mip pyramid (6 levels covers holes up to ~128+ px seamlessly)
    pyr_c: list[np.ndarray] = [cur * cur_m[:, :, None]]
    pyr_w: list[np.ndarray] = [cur_m]
    for _ in range(6):
        prev_c, prev_w = pyr_c[-1], pyr_w[-1]
        if min(prev_w.shape) <= 8:
            break
        nh, nw = max(4, prev_w.shape[0] // 2), max(4, prev_w.shape[1] // 2)
        ds_c = cv2.resize(prev_c, (nw, nh), interpolation=cv2.INTER_AREA)
        ds_w = cv2.resize(prev_w, (nw, nh), interpolation=cv2.INTER_AREA)
        pyr_c.append(ds_c)
        pyr_w.append(ds_w)

    # Normalize coarsest level with global observed median fallback
    med_rgb = np.median(rgb_f32[valid_mask], axis=0)
    coarse_w = pyr_w[-1]
    coarse = np.where(
        coarse_w[:, :, None] > 1e-5,
        pyr_c[-1] / np.maximum(coarse_w[:, :, None], 1e-5),
        med_rgb[None, None, :],
    )

    for lvl in range(len(pyr_w) - 2, -1, -1):
        h, w = pyr_w[lvl].shape
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        cw = pyr_w[lvl]
        obs_here = cw > 1e-3
        nxt = up.copy()
        nxt[obs_here] = np.clip(pyr_c[lvl][obs_here] / cw[obs_here, None], 0.0, 1.0)
        coarse = nxt

    out = rgb_f32.copy()
    fill_here = target_mask & (~valid_mask)
    out[fill_here] = np.clip(coarse[fill_here], 0.0, 1.0)
    return out


def _synthesize_micro_detail_fill(
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    base_pull_push: np.ndarray,
    target_mask: np.ndarray,
    *,
    ao_map: np.ndarray | None = None,
    bbox_diag: float = 1.0,
) -> np.ndarray:
    """Apply subtle deterministic 3D triplanar surface grain over pull-push base color.

    Prevents flat blurry smudges on unseen stone, metal, cloth, or organic surfaces while
    preserving the local color inferred from observed neighbors.
    """
    out = base_pull_push.copy()
    if not target_mask.any():
        return out
    pts = pos_ws[target_mask].astype(np.float32) / max(1e-4, float(bbox_diag))
    nms = np.abs(nrm_ws[target_mask].astype(np.float32))
    use_xy = nms[:, 2] >= np.maximum(nms[:, 0], nms[:, 1])
    use_xz = (~use_xy) & (nms[:, 1] >= nms[:, 0])
    u = np.where(use_xy, pts[:, 0], np.where(use_xz, pts[:, 0], pts[:, 1]))
    v = np.where(use_xy, pts[:, 1], pts[:, 2])

    wave_a = np.sin(u * 42.0 + 1.3 * np.cos(v * 29.0)) * 0.5 + 0.5
    wave_b = np.sin(v * 73.0 - 0.9 * np.sin(u * 51.0)) * 0.5 + 0.5
    grain = 0.90 + 0.14 * (0.55 * wave_a + 0.45 * wave_b)
    col = np.clip(base_pull_push[target_mask] * grain[:, None], 0.0, 1.0)
    if ao_map is not None:
        ao_v = np.clip(ao_map[target_mask], 0.35, 1.0)
        col *= (0.72 + 0.28 * ao_v)[:, None]
    out[target_mask] = np.clip(col, 0.0, 1.0)
    return out


def complete_unseen_surfaces(
    albedo_f32: np.ndarray,
    observed_mask: np.ndarray,
    provenance: np.ndarray,
    island_mask: np.ndarray,
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    *,
    bbox_diag: float,
    zone_config: MaterialZoneConfig | None = None,
    ao_map: np.ndarray | None = None,
    enable_symmetry_fill: bool = True,
    symmetry_max_lab_de: float = 14.0,
    inpaint_radius_px: int = 7,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Complete unseen/occluded surfaces strictly within UV islands with full provenance tracking."""
    out = albedo_f32.copy()
    prov = provenance.copy()
    filled_mask = observed_mask.copy()
    blocked_asym = 0

    # 1. Explicit procedural interior zones (e.g. container interior & lid underside)
    #    Applied ONLY on unobserved texels so observed exterior artwork is never overwritten!
    #    Excludes dark cool/metallic bands when harmonizing base wood color, and softly feathers boundary.
    if zone_config is not None:
        ext_obs = observed_mask & island_mask
        base_wood_rgb = (0.48, 0.30, 0.18)
        if ext_obs.any():
            obs_rgb = albedo_f32[ext_obs]
            obs_hsv = cv2.cvtColor(np.clip(obs_rgb, 0.0, 1.0)[None, :, :], cv2.COLOR_RGB2HSV)[0]
            # Filter warm timber pixels (H 8..46 deg, V > 0.25) so dark metal bands never tint wood!
            warm_wood = (obs_hsv[:, 0] >= 8.0) & (obs_hsv[:, 0] <= 46.0) & (obs_hsv[:, 2] >= 0.25) & (obs_hsv[:, 1] >= 0.18)
            if int(np.sum(warm_wood)) >= 120:
                med = np.median(obs_rgb[warm_wood], axis=0)
            else:
                med = np.median(obs_rgb, axis=0)
            base_wood_rgb = (float(med[0]), float(med[1]), float(med[2]))
        for z in zone_config.zones:
            if z.unseen_fill_strategy == "procedural_wood":
                unseen_z = island_mask & (~filled_mask)
                if z.require_unseen_only or z.spatial_bounds:
                    if z.spatial_bounds:
                        sp_mask = np.zeros(island_mask.shape, dtype=bool)
                        for sb in z.spatial_bounds:
                            sp_mask |= (
                                (pos_ws[:, :, 0] >= sb.bounds_min[0]) & (pos_ws[:, :, 0] <= sb.bounds_max[0])
                                & (pos_ws[:, :, 1] >= sb.bounds_min[1]) & (pos_ws[:, :, 1] <= sb.bounds_max[1])
                                & (pos_ws[:, :, 2] >= sb.bounds_min[2]) & (pos_ws[:, :, 2] <= sb.bounds_max[2])
                            )
                        unseen_z &= sp_mask
                    bw = base_wood_rgb if z.base_color_fallback_rgb is None else tuple(
                        0.55 * base_wood_rgb[i] + 0.45 * (float(z.base_color_fallback_rgb[i]) / 255.0)
                        for i in range(3)
                    )
                    if unseen_z.any():
                        wood = _synthesize_procedural_wood(
                            pos_ws, nrm_ws, unseen_z, bw, ao_map=ao_map, bbox_diag=bbox_diag
                        )
                        # Feather seamlessly along UV borders adjacent to observed wood texels
                        if filled_mask.any():
                            dist_obs = cv2.distanceTransform((~filled_mask).astype(np.uint8), cv2.DIST_L2, 3)
                            feather = np.clip(dist_obs / 10.0, 0.0, 1.0)
                            obs_blur = _pull_push_fill(out, filled_mask, unseen_z)
                            blended_w = obs_blur * (1.0 - feather[:, :, None]) + wood * feather[:, :, None]
                            out[unseen_z] = blended_w[unseen_z]
                        else:
                            out[unseen_z] = wood[unseen_z]
                        prov[unseen_z] = 6  # procedural_material
                        filled_mask |= unseen_z

    # 2. Asymmetry-safe bilateral symmetry fill
    if enable_symmetry_fill:
        out, sym_mask, blocked_asym = _asymmetry_safe_symmetry_fill(
            out,
            filled_mask,
            island_mask,
            pos_ws,
            bbox_diag=bbox_diag,
            max_lab_de=symmetry_max_lab_de,
        )
        prov[sym_mask] = 4  # inferred_symmetry
        filled_mask |= sym_mask

    # 3. Zone/island-constrained pull-push fill + material-aware 3D micro-detail on large unseen patches
    remaining = island_mask & (~filled_mask)
    if remaining.any():
        if filled_mask.any():
            out = _pull_push_fill(out, filled_mask, island_mask)
            # Refine narrow holes (near observed borders) with OpenCV Telea inpainting
            near_obs = cv2.dilate(filled_mask.astype(np.uint8), np.ones((15, 15), dtype=np.uint8), iterations=1).astype(bool)
            small_holes = remaining & near_obs
            if small_holes.any():
                u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
                inp = cv2.inpaint(u8, small_holes.astype(np.uint8) * 255, float(inpaint_radius_px), cv2.INPAINT_TELEA)
                out[small_holes] = inp[small_holes].astype(np.float32) / 255.0

            # Avoid blurry flat smudges on large unobserved patches (e.g. unreferenced interiors/undersides)
            n_rem = int(np.sum(remaining))
            if n_rem >= 200:
                rem_hsv = cv2.cvtColor(np.clip(out[remaining], 0.0, 1.0)[None, :, :], cv2.COLOR_RGB2HSV)[0]
                warm_frac = float(np.mean(
                    (rem_hsv[:, 0] >= 10.0) & (rem_hsv[:, 0] <= 48.0) & (rem_hsv[:, 1] >= 0.20) & (rem_hsv[:, 2] >= 0.18)
                ))
                dist_obs = cv2.distanceTransform((~filled_mask).astype(np.uint8), cv2.DIST_L2, 3)
                feather = np.clip(dist_obs / 8.0, 0.0, 1.0)
                if warm_frac >= 0.45:
                    med_rgb = np.median(out[remaining], axis=0)
                    # Blend 3D triplanar timber grain modulated by local pull-push base color
                    wood_d = _synthesize_procedural_wood(
                        pos_ws,
                        nrm_ws,
                        remaining,
                        (float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])),
                        ao_map=ao_map,
                        bbox_diag=bbox_diag,
                    )
                    blend_w = 0.55 * feather[remaining, None]
                    out[remaining] = np.clip(out[remaining] * (1.0 - blend_w) + wood_d[remaining] * blend_w, 0.0, 1.0)
                else:
                    micro = _synthesize_micro_detail_fill(
                        pos_ws, nrm_ws, out, remaining, ao_map=ao_map, bbox_diag=bbox_diag
                    )
                    blend_w = 0.65 * feather[remaining, None]
                    out[remaining] = np.clip(out[remaining] * (1.0 - blend_w) + micro[remaining] * blend_w, 0.0, 1.0)

            prov[remaining] = 5  # inferred_zone_propagation
            filled_mask |= remaining
        else:
            # Zero observations fallback (e.g. completely interior isolated part)
            out[remaining] = (0.36, 0.30, 0.25)
            prov[remaining] = 6

    return np.clip(out, 0.0, 1.0), prov, blocked_asym


def compute_texturing_coverage_metrics(
    island_mask: np.ndarray,
    bake_cov_mask: np.ndarray | None,
    provenance: np.ndarray,
    confidence: np.ndarray,
    disagree_mask: np.ndarray,
    *,
    blocked_asym_voxels: int = 0,
    per_view_registration: dict[str, dict[str, Any]] | None = None,
) -> TexturingCoverageMetrics:
    """Compute exact coverage metrics separating geometry bake coverage from reference coverage."""
    n_isl = int(np.sum(island_mask))
    if n_isl == 0:
        return TexturingCoverageMetrics()

    geom_cov_pct = (
        100.0 * float(np.sum(island_mask & bake_cov_mask)) / n_isl
        if bake_cov_mask is not None
        else 100.0
    )
    p = provenance[island_mask]
    c_ded = int(np.sum(p == 1))
    c_glb = int(np.sum(p == 2))
    c_bld = int(np.sum(p == 3))
    c_sym = int(np.sum(p == 4))
    c_inf = int(np.sum(p == 5))
    c_prc = int(np.sum(p == 6))
    c_unr = int(np.sum(p == 0))
    c_obs = c_ded + c_glb + c_bld

    mean_conf = float(np.mean(confidence[island_mask])) if n_isl > 0 else 0.0
    dis_pct = 100.0 * float(np.sum(disagree_mask & island_mask)) / n_isl

    return TexturingCoverageMetrics(
        uv_island_pixels=n_isl,
        geometry_bake_coverage_pct=round(geom_cov_pct, 3),
        reference_direct_observed_pct=round(100.0 * c_obs / n_isl, 2),
        reference_dedicated_pct=round(100.0 * c_ded / n_isl, 2),
        reference_global_pct=round(100.0 * c_glb / n_isl, 2),
        reference_blended_pct=round(100.0 * c_bld / n_isl, 2),
        inferred_symmetry_pct=round(100.0 * c_sym / n_isl, 2),
        inferred_zone_propagation_pct=round(100.0 * c_inf / n_isl, 2),
        procedural_fill_pct=round(100.0 * c_prc / n_isl, 2),
        unresolved_pct=round(100.0 * c_unr / n_isl, 3),
        mean_confidence=round(mean_conf, 3),
        high_disagreement_pct=round(dis_pct, 2),
        symmetry_blocked_asymmetric_voxels=int(blocked_asym_voxels),
        per_view_registration=dict(per_view_registration or {}),
    )
