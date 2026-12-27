"""Universal PBR material-zone segmentation, independent zone editing, and ORM texture synthesis.

Zero hardcoded character/asset logic: all zone definitions are pure `MaterialZoneConfig` data.
Packed ORM follows glTF 2.0 / Godot 4.x standard:
  R = Ambient Occlusion (linear)
  G = Roughness (linear)
  B = Metallic (linear)
"""

from __future__ import annotations

import cv2
import numpy as np

from forge3d.texturing.presets import get_preset
from forge3d.texturing.schemas import MaterialZoneConfig, MaterialZoneSpec, PlaneDomain

# Distinct RGB palette for provenance diagnostic map (0..6)
PROVENANCE_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (20, 20, 24),     # unresolved (dark)
    1: (46, 204, 113),   # observed_dedicated (bright green)
    2: (52, 152, 219),   # observed_global (sky blue)
    3: (26, 188, 156),   # blended_multiview (teal)
    4: (241, 196, 15),   # inferred_symmetry (gold)
    5: (230, 126, 34),   # inferred_zone_propagation (orange)
    6: (155, 89, 182),   # procedural_material (purple)
}


def apply_zone_edits(
    config: MaterialZoneConfig,
    overrides: dict[str, dict[str, float | list[float] | None]],
) -> MaterialZoneConfig:
    """Return a new MaterialZoneConfig with independent edits applied to specified zone IDs."""
    cloned = config.model_copy(deep=True)
    for z in cloned.zones:
        ov = overrides.get(z.zone_id)
        if not ov:
            continue
        if "roughness_offset" in ov and ov["roughness_offset"] is not None:
            z.roughness_offset = float(ov["roughness_offset"])
        if "metallic_override" in ov:
            z.metallic_override = float(ov["metallic_override"]) if ov["metallic_override"] is not None else None
        if "albedo_tint_rgb" in ov:
            val = ov["albedo_tint_rgb"]
            z.albedo_tint_rgb = [float(c) for c in val] if isinstance(val, list) else None
    return cloned


def _domain_match_mask(
    pos_ws: np.ndarray,
    island_mask: np.ndarray,
    zone: MaterialZoneSpec,
    component_name: str,
    provenance: np.ndarray | None,
) -> np.ndarray:
    """Evaluate spatial / plane / component / unseen constraints for a single MaterialZoneSpec."""
    m = island_mask.copy()
    if zone.component_names:
        cname_l = component_name.lower()
        if not any(cn.lower() in cname_l for cn in zone.component_names):
            return np.zeros_like(island_mask)
    if zone.require_unseen_only and provenance is not None:
        m &= (provenance >= 4)
    if zone.spatial_bounds:
        sp = np.zeros_like(island_mask)
        for sb in zone.spatial_bounds:
            sp |= (
                (pos_ws[:, :, 0] >= sb.bounds_min[0]) & (pos_ws[:, :, 0] <= sb.bounds_max[0])
                & (pos_ws[:, :, 1] >= sb.bounds_min[1]) & (pos_ws[:, :, 1] <= sb.bounds_max[1])
                & (pos_ws[:, :, 2] >= sb.bounds_min[2]) & (pos_ws[:, :, 2] <= sb.bounds_max[2])
            )
        m &= sp
    if zone.plane_domains:
        pl = np.zeros_like(island_mask)
        for pd in zone.plane_domains:
            orig = np.asarray(pd.origin, dtype=np.float32)
            nrm = np.asarray(pd.normal, dtype=np.float32)
            nrm = nrm / max(1e-8, float(np.linalg.norm(nrm)))
            sign = 1.0 if pd.keep_side == "positive" else -1.0
            sd = np.sum((pos_ws - orig[None, None, :]) * nrm[None, None, :], axis=2) * sign
            pl |= (sd >= 0.0)
        m &= pl
    return m


def classify_material_zones(
    albedo_f32: np.ndarray,
    island_mask: np.ndarray,
    pos_ws: np.ndarray,
    nrm_ws: np.ndarray,
    zone_config: MaterialZoneConfig,
    *,
    component_name: str = "",
    ao_map: np.ndarray | None = None,
    provenance: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Assign each UV island texel to a material zone index using Lab distance + spatial/priority cues.

    Returns (zone_idx_map int32 where -1 = default preset, zone_ids list).
    """
    h, w = island_mask.shape
    zone_idx = np.full((h, w), -1, dtype=np.int32)
    zone_ids = [z.zone_id for z in zone_config.zones]
    if not zone_config.zones or not island_mask.any():
        return zone_idx, zone_ids

    # Edge-preserving bilateral pre-smoothing in RGB->Lab reduces scale/grain speckle
    # strictly for classification (never blurs the exported base_color texture!).
    alb_cls = np.clip(albedo_f32.astype(np.float32), 0.0, 1.0)
    if zone_config.bilateral_smooth_sigma_space > 0.0:
        alb_u8_cls = np.clip(np.round(alb_cls * 255.0), 0, 255).astype(np.uint8)
        alb_u8_cls = cv2.bilateralFilter(
            alb_u8_cls,
            d=5,
            sigmaColor=22.0,
            sigmaSpace=float(max(1.5, zone_config.bilateral_smooth_sigma_space * 2.0)),
        )
        alb_cls = alb_u8_cls.astype(np.float32) / 255.0
    lab = cv2.cvtColor(alb_cls, cv2.COLOR_RGB2LAB)
    best_score = np.full((h, w), np.inf, dtype=np.float32)

    # Higher priority subtracts score bias (wins ties and intentional localized overrides like eyes/armor)
    for zi, z in enumerate(zone_config.zones):
        eligible = _domain_match_mask(pos_ws, island_mask, z, component_name, provenance)
        if z.normal_z_max is not None:
            eligible &= (nrm_ws[:, :, 2] <= float(z.normal_z_max))
        if ao_map is not None:
            if z.ao_max is not None:
                eligible &= (ao_map <= float(z.ao_max))
            if z.ao_min is not None:
                eligible &= (ao_map >= float(z.ao_min))
        if not eligible.any():
            continue

        if z.color_prototypes_rgb:
            # Minimum weighted CIE Lab distance (specular-invariant L* downweighting for bare metals)
            protos_rgb = np.asarray(z.color_prototypes_rgb, dtype=np.float32) / 255.0
            protos_lab = cv2.cvtColor(protos_rgb[None, :, :], cv2.COLOR_RGB2LAB)[0]
            preset_obj = get_preset(z.preset_id)
            is_metal_zone = (z.metallic_override if z.metallic_override is not None else preset_obj.metallic_base) >= 0.5
            l_wt = float(zone_config.metal_luma_weight) if (zone_config.specular_invariant_metals and is_metal_zone) else 1.0
            ey, ex = np.nonzero(eligible)
            pix_lab = lab[ey, ex]
            min_de = np.full(len(ey), np.inf, dtype=np.float32)
            for pl in protos_lab:
                diff = pix_lab - pl[None, :]
                if l_wt != 1.0:
                    d = np.sqrt((diff[:, 0] * l_wt) ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2)
                else:
                    d = np.linalg.norm(diff, axis=1)
                min_de = np.minimum(min_de, d)
            within = min_de <= float(z.color_tolerance_de)
            if not within.any():
                continue
            # Priority shifts score favorably while keeping Lab proximity decisive among equal-priority zones
            score = min_de - float(z.priority) * 0.65
            ey_w, ex_w, sc_w = ey[within], ex[within], score[within]
            better = sc_w < best_score[ey_w, ex_w]
            by, bx = ey_w[better], ex_w[better]
            zone_idx[by, bx] = zi
            best_score[by, bx] = sc_w[better]
        else:
            # Spatial/unseen-only zone without color filter (e.g. chest interior procedural wood!)
            score_val = -100.0 - float(z.priority) * 2.0
            better = eligible & (score_val < best_score)
            zone_idx[better] = zi
            best_score[better] = score_val

    # Tiny majority-vote cleanup removes isolated 1-2px color speckle inside zones
    if zone_config.bilateral_smooth_sigma_space > 0.0 and len(zone_config.zones) > 0:
        valid = island_mask & (zone_idx >= 0)
        if valid.any():
            z_u8 = np.where(valid, zone_idx + 1, 0).astype(np.uint8)
            med = cv2.medianBlur(z_u8, 3)
            # Do not erode ultra-high-priority small zones (e.g. eyes, tiny rivets)
            protect = np.zeros_like(island_mask)
            for zi, z in enumerate(zone_config.zones):
                if z.priority >= 80:
                    protect |= (zone_idx == zi)
            replace = valid & (~protect) & (med > 0)
            zone_idx[replace] = med[replace].astype(np.int32) - 1

    # Connected-component speckle cleanup eliminates stray isolated metallic/wrong-material islands
    min_px = int(getattr(zone_config, "min_region_px", 0) or 0)
    if min_px > 0 and len(zone_config.zones) > 0:
        for zi, z in enumerate(zone_config.zones):
            if z.priority >= 80:
                continue  # preserve intentional small features like eyes
            zm = (zone_idx == zi) & island_mask
            if not zm.any():
                continue
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(zm.astype(np.uint8), connectivity=8)
            if n_cc <= 1:
                continue
            small_ids = [ci for ci in range(1, n_cc) if int(stats[ci, cv2.CC_STAT_AREA]) < min_px]
            if not small_ids:
                continue
            small_mask = np.isin(labels, small_ids)
            # Replace each stray island with nearest dominant surrounding zone via median pass
            z_work = np.where(island_mask & (~small_mask) & (zone_idx >= 0), zone_idx + 1, 0).astype(np.uint8)
            for _ in range(3):
                dil = cv2.dilate(z_work, np.ones((3, 3), dtype=np.uint8), iterations=1)
                fill_here = small_mask & (z_work == 0) & (dil > 0)
                if not fill_here.any():
                    break
                z_work[fill_here] = dil[fill_here]
            filled = small_mask & (z_work > 0)
            zone_idx[filled] = z_work[filled].astype(np.int32) - 1

    return zone_idx, zone_ids


def synthesize_pbr_maps(
    albedo_f32: np.ndarray,
    island_mask: np.ndarray,
    zone_idx: np.ndarray,
    zone_config: MaterialZoneConfig,
    *,
    ao_map: np.ndarray,
    curvature_map: np.ndarray | None = None,
    cavity_map: np.ndarray | None = None,
    provenance: np.ndarray | None = None,
) -> dict[str, Any]:
    """Synthesize albedo (with optional zone tint/HSV edits), roughness, metallic, packed ORM & diag maps.

    Returns dict with uint8 arrays:
      base_color_rgb, roughness_u8, metallic_u8, ao_u8, orm_rgb (R=AO, G=Rough, B=Metal),
      material_zones_rgb, provenance_rgb, coverage_overlay_rgb, confidence_u8 (if provided later),
      zone_pixel_shares_pct
    """
    h, w = island_mask.shape
    alb = np.clip(albedo_f32.astype(np.float32), 0.0, 1.0).copy()
    default_preset = get_preset(zone_config.default_preset_id)

    rough = np.full((h, w), default_preset.roughness_base, dtype=np.float32)
    metal = np.full((h, w), default_preset.metallic_base, dtype=np.float32)
    r_min = np.full((h, w), default_preset.roughness_min, dtype=np.float32)
    r_max = np.full((h, w), default_preset.roughness_max, dtype=np.float32)
    curv_g = np.full((h, w), default_preset.curvature_roughness_gain, dtype=np.float32)
    cav_g = np.full((h, w), default_preset.cavity_roughness_gain, dtype=np.float32)

    zones_viz = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    zones_viz[island_mask] = (140, 144, 152)

    n_isl = max(1, int(np.sum(island_mask)))
    zone_shares: dict[str, float] = {}

    for zi, z in enumerate(zone_config.zones):
        zm = island_mask & (zone_idx == zi)
        cnt = int(np.sum(zm))
        zone_shares[z.zone_id] = round(100.0 * cnt / n_isl, 2)
        if cnt == 0:
            continue
        preset = get_preset(z.preset_id)
        rough[zm] = float(np.clip(preset.roughness_base + z.roughness_offset, 0.03, 1.0))
        r_min[zm] = float(np.clip(preset.roughness_min + z.roughness_offset, 0.03, 1.0))
        r_max[zm] = float(np.clip(preset.roughness_max + z.roughness_offset, 0.03, 1.0))
        metal[zm] = float(preset.metallic_base if z.metallic_override is None else z.metallic_override)
        curv_g[zm] = float(preset.curvature_roughness_gain)
        cav_g[zm] = float(preset.cavity_roughness_gain)
        zones_viz[zm] = tuple(int(c) for c in z.display_color_rgb[:3])

        # Independent editable albedo tint / HSV adjustment
        if z.albedo_tint_rgb is not None:
            tint = np.asarray(z.albedo_tint_rgb[:3], dtype=np.float32)
            alb[zm] = np.clip(alb[zm] * tint[None, :], 0.0, 1.0)
        if z.albedo_hsv_adjust is not None and len(z.albedo_hsv_adjust) == 3:
            dh, ss, vs = float(z.albedo_hsv_adjust[0]), float(z.albedo_hsv_adjust[1]), float(z.albedo_hsv_adjust[2])
            hsv = cv2.cvtColor(alb[zm][None, :, :], cv2.COLOR_RGB2HSV)[0]
            hsv[:, 0] = (hsv[:, 0] + dh) % 360.0
            hsv[:, 1] = np.clip(hsv[:, 1] * ss, 0.0, 1.0)
            hsv[:, 2] = np.clip(hsv[:, 2] * vs, 0.0, 1.0)
            alb[zm] = np.clip(cv2.cvtColor(hsv[None, :, :], cv2.COLOR_HSV2RGB)[0], 0.0, 1.0)

    # Curvature & cavity micro-roughness breakup (prevents uniformly glossy/plastic surfaces!)
    if curvature_map is not None:
        # Baked pointiness curvature mapped [0.45..0.55] -> [0..1]; >0.5 convex worn ridge, <0.5 concave
        c_delta = np.clip(curvature_map.astype(np.float32) - 0.5, -0.5, 0.5) * 2.0
        rough += c_delta * curv_g
    if cavity_map is not None:
        # Short-radius AO cavity: dark crevice (near 0) gets rougher
        cav_occ = 1.0 - np.clip(cavity_map.astype(np.float32), 0.0, 1.0)
        rough += cav_occ * cav_g

    # Subtle high-frequency albedo luminance roughness variation so broad surfaces look tactile
    luma = 0.2126 * alb[:, :, 0] + 0.7152 * alb[:, :, 1] + 0.0722 * alb[:, :, 2]
    local_l = cv2.GaussianBlur(luma, (0, 0), sigmaX=6.0, sigmaY=6.0)
    micro_var = np.clip((local_l - luma) * 0.35, -0.05, 0.05)
    rough = np.clip(rough + micro_var, r_min, r_max)
    metal = np.clip(metal, 0.0, 1.0)
    # UV-island-constrained soft boundary feathering prevents jagged metallic/roughness stair-steps
    fsig = float(getattr(zone_config, "pbr_boundary_feather_sigma", 0.0) or 0.0)
    if fsig > 0.0 and island_mask.any():
        mf = island_mask.astype(np.float32)
        denom = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigmaX=fsig, sigmaY=fsig), 1e-4)
        rough_s = cv2.GaussianBlur(rough * mf, (0, 0), sigmaX=fsig, sigmaY=fsig) / denom
        metal_s = cv2.GaussianBlur(metal * mf, (0, 0), sigmaX=fsig, sigmaY=fsig) / denom
        rough = np.where(island_mask, np.clip(rough_s, 0.03, 1.0), rough)
        metal = np.where(island_mask, np.clip(metal_s, 0.0, 1.0), metal)
    ao_c = np.clip(ao_map.astype(np.float32), 0.0, 1.0)

    ao_u8 = np.clip(np.round(ao_c * 255.0), 0, 255).astype(np.uint8)
    rough_u8 = np.clip(np.round(rough * 255.0), 0, 255).astype(np.uint8)
    metal_u8 = np.clip(np.round(metal * 255.0), 0, 255).astype(np.uint8)
    base_u8 = np.clip(np.round(alb * 255.0), 0, 255).astype(np.uint8)
    # glTF 2.0 / Godot 4.x packed ORM: R=AO, G=Roughness, B=Metallic
    orm_u8 = np.stack([ao_u8, rough_u8, metal_u8], axis=2)

    prov_viz = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)
    cov_overlay = np.full((h, w, 3), (16, 18, 22), dtype=np.uint8)
    if provenance is not None:
        for code, rgb in PROVENANCE_COLORS_RGB.items():
            prov_viz[island_mask & (provenance == code)] = rgb
        # Simplified overlay: green=direct ref observed, gold=symmetry, orange=inferred, purple=procedural
        cov_overlay[island_mask & (provenance >= 1) & (provenance <= 3)] = (48, 202, 118)
        cov_overlay[island_mask & (provenance == 4)] = (242, 198, 32)
        cov_overlay[island_mask & (provenance == 5)] = (234, 128, 36)
        cov_overlay[island_mask & (provenance == 6)] = (162, 92, 196)
        cov_overlay[island_mask & (provenance == 0)] = (228, 56, 64)

    default_cnt = int(np.sum(island_mask & (zone_idx == -1)))
    if default_cnt > 0:
        zone_shares[f"_default:{zone_config.default_preset_id}"] = round(100.0 * default_cnt / n_isl, 2)

    return {
        "base_color_rgb": base_u8,
        "roughness_u8": rough_u8,
        "metallic_u8": metal_u8,
        "ao_u8": ao_u8,
        "orm_rgb": orm_u8,
        "material_zones_rgb": zones_viz,
        "provenance_rgb": prov_viz,
        "coverage_overlay_rgb": cov_overlay,
        "zone_pixel_shares_pct": zone_shares,
    }
