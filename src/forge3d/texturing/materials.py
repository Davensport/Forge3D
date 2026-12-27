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
from forge3d.texturing.schemas import MaterialZoneConfig, MaterialZoneSpec, PlaneDomain, StylizedMaterialConfig


def apply_ao_policy(
    ao_map: np.ndarray,
    provenance: np.ndarray | None,
    island_mask: np.ndarray,
    style_config: StylizedMaterialConfig | None,
) -> np.ndarray:
    """Apply configurable AO policy avoiding double-darkening on reference-projected texels."""
    ao_raw = np.clip(ao_map.astype(np.float32), 0.0, 1.0)
    if style_config is None or style_config.ao_policy == "full_baked":
        return ao_raw
    if style_config.ao_policy == "none":
        return np.ones_like(ao_raw, dtype=np.float32)

    obs_s = float(style_config.ao_observed_strength)
    unseen_s = float(style_config.ao_unseen_strength)
    floor_v = float(style_config.ao_floor)
    ao_obs = np.maximum(floor_v, 1.0 - obs_s * (1.0 - ao_raw))
    ao_unseen = np.maximum(floor_v * 0.72, 1.0 - unseen_s * (1.0 - ao_raw))

    if provenance is None:
        return np.where(island_mask, ao_obs, ao_raw).astype(np.float32)

    is_obs = ((provenance >= 1) & (provenance <= 3)).astype(np.float32)
    # Feather AO strength across observed <-> unseen borders so no seam appears
    w_obs = cv2.GaussianBlur(is_obs, (0, 0), sigmaX=2.2, sigmaY=2.2)
    out = w_obs * ao_obs + (1.0 - w_obs) * ao_unseen
    return np.where(island_mask, np.clip(out, 0.0, 1.0), ao_raw).astype(np.float32)


def _classify_cluster_preset(
    *,
    hsv_mean: tuple[float, float, float],
    area_frac: float,
    curv_mean: float,
    luma_std: float,
    asset_hint: str,
    sat_p80: float = 0.0,
    v_p90: float = 0.0,
    category_hint: str = "",
) -> tuple[str, str, tuple[int, int, int]]:
    """Classify a single color/geometry cluster into a universal PBR preset (zero hardcoded boxes).

    hsv_mean uses OpenCV float HSV: H in [0..360], S in [0..1], V in [0..1].
    """
    h, s, v = hsv_mean

    if asset_hint == "hard_surface_prop":
        # 1. True bright yellow-gold/brass hardware ONLY (never warm orange/tan wooden planks!)
        if (42.0 <= h <= 62.0) and s >= 0.36 and v >= 0.56 and area_frac <= 0.10 and curv_mean >= 0.502:
            return "polished_metal", "Brass/Gold Hardware", (245, 206, 68)
        # 2. Vivid teal/cyan gemstone or glass accent
        if (145.0 <= h <= 200.0) and s >= 0.34 and area_frac <= 0.08:
            return "glass_eye_wet", "Gem/Accent", (52, 204, 196)
        # 3. Achromatic / cool-slate dark & mid forged iron/steel vs painted metal
        if (s <= 0.22 and 0.05 <= v <= 0.54) or ((185.0 <= h <= 265.0) and s <= 0.34 and v <= 0.48):
            if (185.0 <= h <= 265.0) and s > 0.20:
                return "painted_metal", "Painted Metal", (86, 128, 168)
            return "forged_metal", "Forged Iron/Steel", (72, 108, 152)
        # 4. Bright worn/brushed steel & silver
        if s <= 0.18 and 0.54 < v <= 0.88:
            if luma_std >= 0.032 or curv_mean >= 0.495 or area_frac <= 0.38:
                return "weathered_metal", "Worn/Brushed Steel", (128, 154, 186)
            return "stone_concrete", "Stone/Concrete", (148, 152, 158)
        # 5. Very bright neutral white (ceramic/porcelain or stone — never accidental metal)
        if s <= 0.10 and v > 0.88:
            if area_frac <= 0.20:
                return "ceramic_porcelain", "Ceramic/White Trim", (214, 218, 224)
            return "stone_concrete", "Light Stone/Plaster", (176, 180, 186)
        # 6. Very dark warm leather/charred grain
        if (8.0 <= h <= 36.0) and s >= 0.24 and v <= 0.24 and area_frac <= 0.18:
            return "leather", "Dark Leather/Trim", (122, 78, 48)
        # 7. Warm browns, tans & ochres -> strictly matte dielectric timber/wood
        if (6.0 <= h <= 48.0) and s >= 0.20:
            return "wood", "Wood Planks", (178, 118, 66)
        # 8. Neutral fallback
        if s <= 0.18:
            return "stone_concrete", "Stone/Matte Surface", (148, 152, 158)
        return "wood", "Wood", (178, 118, 66)

    if asset_hint == "organic_character":
        if (32.0 <= h <= 60.0) and s >= 0.26 and v >= 0.46 and area_frac <= 0.06:
            return "polished_metal", "Brass Buckle/Hardware", (245, 208, 66)
        if (145.0 <= h <= 215.0) and s >= 0.12 and v <= 0.58:
            return "cloth_fabric", "Cool Cloth/Scarf", (64, 148, 138)
        if (6.0 <= h <= 34.0) and 0.16 <= s <= 0.56 and 0.44 <= v <= 0.88:
            return "human_skin", "Skin", (236, 182, 148)
        if v <= 0.28 and s <= 0.38:
            if h >= 12.0 and h <= 38.0 and s >= 0.18:
                return "hair_fur", "Dark Hair/Beard", (96, 62, 42)
            return "cloth_fabric", "Dark Cloth/Trousers", (88, 92, 106)
        if (10.0 <= h <= 38.0) and s >= 0.22 and 0.22 <= v <= 0.54:
            return "leather", "Leather Gear", (146, 94, 58)
        return "cloth_fabric", "Fabric/Sleeves", (192, 174, 140)

    if asset_hint == "organic_creature":
        # Tiny vivid orange/amber eye accents
        if (10.0 <= h <= 38.0) and s >= 0.58 and v >= 0.50 and area_frac <= 0.03:
            return "glass_eye_wet", "Glossy Eye", (255, 136, 24)
        # Small golden buckles/rivets
        if (34.0 <= h <= 60.0) and s >= 0.28 and v >= 0.48 and area_frac <= 0.05:
            return "polished_metal", "Gold Buckle", (245, 208, 66)
        # Copper/bronze armor (saturated warm midtone with elevated luma contrast/curvature)
        if (6.0 <= h <= 36.0) and s >= 0.30 and 0.24 <= v <= 0.88 and area_frac <= 0.20:
            if curv_mean >= 0.49 or luma_std >= 0.05:
                return "weathered_metal", "Copper/Bronze Armor", (218, 112, 60)
        # Cool blue/slate scales
        if 175.0 <= h <= 255.0:
            return "reptilian_scales", "Blue-Slate Scales", (64, 108, 168)
        # Cream/ivory underbelly, horns & claws
        if v >= 0.50 and s <= 0.38:
            return "horn_bone", "Cream/Ivory", (228, 214, 180)
        # Dark warm leather harness/straps
        if (8.0 <= h <= 36.0) and v <= 0.42:
            return "leather", "Leather Straps", (132, 86, 52)
        return "reptilian_scales", "Scales", (78, 118, 168)

    if asset_hint == "vegetation":
        if 65.0 <= h <= 165.0 and s >= 0.18:
            return "leaves_vegetation", "Foliage", (84, 168, 76)
        return "wood", "Bark/Wood", (132, 92, 64)

    if asset_hint == "architecture":
        if (28.0 <= h <= 58.0) and s >= 0.30 and v >= 0.45 and area_frac <= 0.12:
            return "polished_metal", "Metal Trim", (220, 184, 96)
        if (185.0 <= h <= 255.0) and v <= 0.42:
            return "painted_metal", "Painted Metal", (76, 108, 148)
        if (12.0 <= h <= 42.0) and s >= 0.25:
            return "wood", "Wood", (168, 112, 68)
        return "stone_concrete", "Stone/Masonry", (148, 152, 158)

    # Generic auto fallback: hue/saturation/value heuristics with restrained metallic assignment
    if (30.0 <= h <= 58.0) and s >= 0.30 and v >= 0.48 and area_frac <= 0.08:
        return "polished_metal", "Metal Accent", (236, 198, 72)
    if 65.0 <= h <= 160.0 and s >= 0.25:
        return "leaves_vegetation", "Foliage", (84, 168, 76)
    if 185.0 <= h <= 255.0 and v <= 0.42:
        return "painted_metal", "Dark Painted Surface", (74, 112, 154)
    if 10.0 <= h <= 40.0 and s >= 0.24 and v <= 0.48:
        return "leather", "Dark Organic/Leather", (138, 88, 56)
    return "stone_concrete", "Default Matte", (148, 152, 160)


def auto_infer_material_zones(
    albedo_f32: np.ndarray,
    island_mask: np.ndarray,
    *,
    curvature_map: np.ndarray | None = None,
    provenance: np.ndarray | None = None,
    style_config: StylizedMaterialConfig | None = None,
    num_clusters: int = 10,
    min_region_px: int = 48,
) -> tuple[np.ndarray, MaterialZoneConfig]:
    """Unsupervised Lab k-means material-zone inference (ZERO hardcoded per-asset boxes/RGB tables)."""
    sc = style_config or StylizedMaterialConfig()
    h, w = island_mask.shape
    zone_idx = np.full((h, w), -1, dtype=np.int32)
    default_preset = {
        "hard_surface_prop": "wood",
        "organic_character": "cloth_fabric",
        "organic_creature": "reptilian_scales",
        "vegetation": "leaves_vegetation",
        "architecture": "stone_concrete",
    }.get(sc.asset_hint, "stone_concrete")
    cfg = MaterialZoneConfig(
        asset_name=f"auto_{sc.asset_hint}",
        default_preset_id=default_preset,
        zones=[],
        style_config=sc,
        min_region_px=min_region_px,
        pbr_boundary_feather_sigma=1.5,
    )
    if not island_mask.any():
        return zone_idx, cfg

    alb_u8 = np.clip(np.round(np.clip(albedo_f32, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    alb_sm = cv2.bilateralFilter(alb_u8, d=5, sigmaColor=24.0, sigmaSpace=5.0)
    lab = cv2.cvtColor(alb_sm.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(alb_sm.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)

    # Focus k-means on observed texels when available so procedural fill doesn't dominate clusters
    obs_mask = island_mask & (provenance >= 1) & (provenance <= 3) if provenance is not None else island_mask
    if int(np.sum(obs_mask)) < 500:
        obs_mask = island_mask
    ys_o, xs_o = np.nonzero(obs_mask)
    stride = max(1, len(ys_o) // 24000)
    feats = lab[ys_o[::stride], xs_o[::stride]].astype(np.float32)
    k = max(2, min(int(num_clusters), len(feats) // 32))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(feats, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Assign all island pixels to nearest Lab cluster center (fast vectorized)
    iy, ix = np.nonzero(island_mask)
    pix_lab = lab[iy, ix]  # (N, 3)
    dists = np.empty((len(iy), k), dtype=np.float32)
    for ci in range(k):
        dists[:, ci] = np.linalg.norm(pix_lab - centers[ci][None, :], axis=1)
    lbl_flat = np.argmin(dists, axis=1).astype(np.int32)
    zone_idx[iy, ix] = lbl_flat

    n_isl = max(1, int(np.sum(island_mask)))
    zones: list[MaterialZoneSpec] = []
    for ci in range(k):
        cm = island_mask & (zone_idx == ci)
        cnt = int(np.sum(cm))
        area_f = cnt / float(n_isl)
        if cnt > 0:
            ch = float(np.median(hsv[cm, 0]))
            cs = float(np.median(hsv[cm, 1]))
            cv_val = float(np.median(hsv[cm, 2]))
            sat_p80 = float(np.percentile(hsv[cm, 1], 80))
            v_p90 = float(np.percentile(hsv[cm, 2], 90))
            l_std = float(np.std(lab[cm, 0]) / 100.0)
            c_mean = float(np.mean(curvature_map[cm])) if curvature_map is not None else 0.5
        else:
            ch, cs, cv_val, sat_p80, v_p90, l_std, c_mean = 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5
        preset_id, label, disp_rgb = _classify_cluster_preset(
            hsv_mean=(ch, cs, cv_val),
            area_frac=area_f,
            curv_mean=c_mean,
            luma_std=l_std,
            asset_hint=sc.asset_hint,
            sat_p80=sat_p80,
            v_p90=v_p90,
        )
        # Convert representative Lab center back to RGB for documentation/UI swatch
        c_rgb = np.clip(np.round(cv2.cvtColor(centers[ci : ci + 1][None, :, :], cv2.COLOR_LAB2RGB)[0, 0] * 255.0), 0, 255).astype(int).tolist()
        zones.append(
            MaterialZoneSpec(
                zone_id=f"auto_c{ci}_{preset_id}",
                label=f"{label} (c{ci})",
                preset_id=preset_id,
                color_prototypes_rgb=[c_rgb],
                display_color_rgb=list(disp_rgb),
                priority=20,
            )
        )

    # Procedural interior override (unseen wood interior stays wood, never metallic!)
    if provenance is not None and sc.asset_hint == "hard_surface_prop":
        proc_m = island_mask & (provenance == 6)
        if proc_m.any():
            proc_zi = len(zones)
            zone_idx[proc_m] = proc_zi
            zones.append(
                MaterialZoneSpec(
                    zone_id="auto_procedural_interior",
                    label="Procedural Interior Wood",
                    preset_id="wood",
                    require_unseen_only=True,
                    unseen_fill_strategy="procedural_wood",
                    display_color_rgb=[168, 98, 202],
                    priority=80,
                )
            )

    cfg.zones = zones
    # Light majority-vote cleanup removes isolated 1-2px speckle without erasing small accents
    if min_region_px > 0 and island_mask.any():
        z_u8 = np.where(island_mask & (zone_idx >= 0), zone_idx + 1, 0).astype(np.uint8)
        med = cv2.medianBlur(z_u8, 3)
        rep = island_mask & (med > 0)
        zone_idx[rep] = med[rep].astype(np.int32) - 1
    return zone_idx, cfg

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
            eff_min = 24 if z.preset_id in ("forged_metal", "weathered_metal", "polished_metal") else min_px
            zm = (zone_idx == zi) & island_mask
            if not zm.any():
                continue
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(zm.astype(np.uint8), connectivity=8)
            if n_cc <= 1:
                continue
            small_ids = [ci for ci in range(1, n_cc) if int(stats[ci, cv2.CC_STAT_AREA]) < eff_min]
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
    sc = zone_config.style_config
    style_mode = sc.style_mode if sc is not None else "realistic"

    # Soft-knee stylized shadow floor lift: rescues crushed dark cloth/scales without washing out midtones!
    if sc is not None and sc.style_mode == "stylized" and sc.shadow_lift_floor_l > 0.0 and island_mask.any():
        lab_alb = cv2.cvtColor(alb, cv2.COLOR_RGB2LAB)
        L = lab_alb[:, :, 0]
        floor_l = float(sc.shadow_lift_floor_l)
        knee = floor_l * 2.2
        in_knee = island_mask & (L < knee)
        if in_knee.any():
            # Smooth Hermite lift: strongest near L=0, tapers to exact 0 at L=knee
            t = np.clip(L[in_knee] / max(1e-4, knee), 0.0, 1.0)
            lift = (1.0 - t) ** 2 * floor_l * 0.65
            lab_alb[:, :, 0][in_knee] = np.clip(L[in_knee] + lift, 0.0, 100.0)
            alb = np.clip(cv2.cvtColor(lab_alb, cv2.COLOR_LAB2RGB), 0.0, 1.0)

    default_preset = get_preset(zone_config.default_preset_id, style_mode=style_mode)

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

    strict_dielectric = np.full((h, w), default_preset.metallic_max <= 0.0, dtype=bool)
    for zi, z in enumerate(zone_config.zones):
        zm = island_mask & (zone_idx == zi)
        cnt = int(np.sum(zm))
        zone_shares[z.zone_id] = round(100.0 * cnt / n_isl, 2)
        if cnt == 0:
            continue
        preset = get_preset(z.preset_id, style_mode=style_mode)
        eff_r_base = float(np.clip(preset.roughness_base + z.roughness_offset, 0.03, 1.0))
        eff_r_min = float(np.clip(preset.roughness_min + z.roughness_offset, 0.03, 1.0))
        eff_r_max = float(np.clip(preset.roughness_max + z.roughness_offset, 0.03, 1.0))
        eff_m = float(preset.metallic_base if z.metallic_override is None else z.metallic_override)
        if sc is not None and sc.style_mode == "stylized":
            if eff_m < 0.35 and z.preset_id != "glass_eye_wet":
                eff_r_min = max(eff_r_min, float(sc.min_dielectric_roughness))
                eff_r_base = max(eff_r_base, eff_r_min)
                eff_r_max = max(eff_r_max, eff_r_base)
            eff_m = min(eff_m, float(sc.max_metallic_cap))
        rough[zm] = eff_r_base
        r_min[zm] = eff_r_min
        r_max[zm] = eff_r_max
        metal[zm] = eff_m
        strict_dielectric[zm] = (eff_m <= 0.0 and preset.metallic_max <= 0.0)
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
        # Keep broad dielectric interiors strictly non-metallic (allow <= 1px border transition only)
        if strict_dielectric.any():
            dielec_core = cv2.erode(strict_dielectric.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
            metal[dielec_core] = 0.0
    ao_c = apply_ao_policy(ao_map, provenance, island_mask, sc)
    # Pin tiny glossy eye zones to AO=1.0 so bright iris/pupil colors never crush in sockets
    if sc is not None and len(zone_config.zones) > 0:
        for zi, z in enumerate(zone_config.zones):
            if z.preset_id == "glass_eye_wet":
                ao_c[island_mask & (zone_idx == zi)] = 1.0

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
