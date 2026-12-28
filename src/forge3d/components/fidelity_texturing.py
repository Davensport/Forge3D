"""High-resolution master-harmonized & reference-guided component PBR texturing.

Reuses Forge3D's existing `projection.extract_reference_foreground` and GLB binary parsing
to extract real material swatches (wood, dark wood, forged iron, brushed steel, carved stone,
clean tabletop wood patch) directly from the original 2K/4K textured master GLB — then
synthesizes seamless 1K/2K PBR texture sets (`base_color.png`, `normal.png`, `orm.png`)
Lab color-matched to the master so reconstructed/repaired components blend seamlessly with
preserved AI geometry instead of looking like flat 512px plastic primitives.
"""

from __future__ import annotations

import io
import json
import logging
import math
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from forge3d.components.modular_textures import _height_to_normal_u8, _tileable_fbm
from forge3d.texturing.projection import extract_reference_foreground

logger = logging.getLogger(__name__)


def extract_glb_embedded_textures(glb_path: str | Path) -> dict[str, np.ndarray]:
    """Read embedded PBR textures (base_color, normal_tangent, orm) directly from a GLB."""
    p = Path(glb_path)
    if not p.exists():
        return {}
    raw = p.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        return {}
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        return {}
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    if bin_off + 8 > len(raw):
        return {}
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != 0x004E4942:
        return {}
    bin_data = raw[bin_off + 8 : bin_off + 8 + bin_len]

    images = gltf.get("images") or []
    bvs = gltf.get("bufferViews") or []
    textures = gltf.get("textures") or []
    mats = gltf.get("materials") or []

    def _decode_img_idx(idx: int | None) -> np.ndarray | None:
        if idx is None or idx < 0 or idx >= len(images):
            return None
        im_def = images[idx]
        bv_idx = im_def.get("bufferView")
        if bv_idx is None or bv_idx >= len(bvs):
            return None
        bv = bvs[bv_idx]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        if off + ln > len(bin_data) or ln <= 0:
            return None
        try:
            with Image.open(io.BytesIO(bin_data[off : off + ln])) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None

    def _tex_to_img(tex_info: dict[str, Any] | None) -> np.ndarray | None:
        if not tex_info:
            return None
        ti = tex_info.get("index")
        if ti is None or ti >= len(textures):
            return None
        src = textures[ti].get("source")
        return _decode_img_idx(src)

    out: dict[str, np.ndarray] = {}
    if mats:
        m = mats[0]
        pbr = m.get("pbrMetallicRoughness") or {}
        bc = _tex_to_img(pbr.get("baseColorTexture"))
        if bc is not None:
            out["base_color"] = bc
        orm = _tex_to_img(pbr.get("metallicRoughnessTexture"))
        if orm is not None:
            out["orm"] = orm
        nrm = _tex_to_img(m.get("normalTexture"))
        if nrm is not None:
            out["normal_tangent"] = nrm

    # Fallback: pick by image name
    if "base_color" not in out:
        for i, im_def in enumerate(images):
            nm = str(im_def.get("name", "")).lower()
            if "color" in nm or "albedo" in nm or "diffuse" in nm:
                arr = _decode_img_idx(i)
                if arr is not None:
                    out["base_color"] = arr
                    break
    return out


def audit_glb_textures(glb_path: str | Path) -> dict[str, Any]:
    """Return count, min/max resolutions, and embedded image names for any GLB."""
    p = Path(glb_path)
    if not p.exists():
        return {"images": 0, "min_res": 0, "max_res": 0, "sizes": [], "materials": 0, "has_uv0": False}
    raw = p.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        return {"images": 0, "min_res": 0, "max_res": 0, "sizes": [], "materials": 0, "has_uv0": False}
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        return {"images": 0, "min_res": 0, "max_res": 0, "sizes": [], "materials": 0, "has_uv0": False}
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, _ = struct.unpack_from("<II", raw, bin_off) if bin_off + 8 <= len(raw) else (0, 0)
    bin_data = raw[bin_off + 8 : bin_off + 8 + bin_len] if bin_len > 0 else b""
    bvs = gltf.get("bufferViews") or []
    sizes: list[tuple[int, int]] = []
    for im_def in gltf.get("images") or []:
        bv_idx = im_def.get("bufferView")
        if bv_idx is None or bv_idx >= len(bvs):
            continue
        bv = bvs[bv_idx]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        try:
            with Image.open(io.BytesIO(bin_data[off : off + ln])) as im:
                sizes.append((int(im.width), int(im.height)))
        except Exception:
            pass
    has_uv0 = any(
        "TEXCOORD_0" in ((prim.get("attributes") or {}))
        for m in (gltf.get("meshes") or [])
        for prim in (m.get("primitives") or [])
    )
    dims = [max(w, h) for w, h in sizes]
    return {
        "images": len(sizes),
        "min_res": min(dims) if dims else 0,
        "max_res": max(dims) if dims else 0,
        "sizes": sizes,
        "materials": len(gltf.get("materials") or []),
        "has_uv0": has_uv0,
    }


def _median_rgb_or(pixels: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    if len(pixels) < 32:
        return np.array(fallback, dtype=np.float32)
    return np.median(pixels.astype(np.float32) / 255.0, axis=0).astype(np.float32)


def _std_rgb_or(pixels: np.ndarray, fallback: float = 0.06) -> np.ndarray:
    if len(pixels) < 32:
        return np.full(3, fallback, dtype=np.float32)
    return np.clip(np.std(pixels.astype(np.float32) / 255.0, axis=0), 0.02, 0.16).astype(np.float32)


def extract_master_material_swatches(
    source_glb_path: str | Path,
    reference_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Extract real material RGB/roughness/metallic palettes from master GLB + optional refs."""
    texs = extract_glb_embedded_textures(source_glb_path)
    bc = texs.get("base_color")
    orm = texs.get("orm")

    swatches: dict[str, Any] = {
        "has_master_texture": bc is not None,
        "master_res": int(max(bc.shape[:2])) if bc is not None else 0,
        "wood_rgb": [0.46, 0.30, 0.17],
        "wood_dark_rgb": [0.27, 0.17, 0.09],
        "wood_rough": 0.78,
        "iron_rgb": [0.22, 0.22, 0.24],
        "iron_rough": 0.44,
        "iron_metal": 0.85,
        "steel_rgb": [0.68, 0.71, 0.75],
        "steel_rough": 0.24,
        "steel_metal": 0.92,
        "stone_rgb": [0.38, 0.37, 0.35],
        "stone_rough": 0.84,
        "rope_rgb": [0.56, 0.44, 0.28],
        "source_notes": [],
    }

    if bc is None:
        return swatches

    # Downsample to 512px max for fast deterministic color clustering
    h, w = bc.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    bc_s = cv2.resize(bc, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    if orm is not None:
        orm_s = cv2.resize(orm, (bc_s.shape[1], bc_s.shape[0]), interpolation=cv2.INTER_AREA)
        rough = orm_s[:, :, 1].astype(np.float32) / 255.0
        metal = orm_s[:, :, 2].astype(np.float32) / 255.0
    else:
        rough = np.full(bc_s.shape[:2], 0.65, dtype=np.float32)
        metal = np.zeros(bc_s.shape[:2], dtype=np.float32)

    hsv = cv2.cvtColor(bc_s, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.float32) * 2.0  # 0..360
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    non_gutter = val > 0.04

    # 1. Warm brown wood cluster (non-metallic, warm hue 12..52 deg, moderate sat, avoids green/red potions!)
    wood_mask = non_gutter & (metal < 0.35) & (hue >= 10.0) & (hue <= 56.0) & (sat >= 0.14) & (sat <= 0.85) & (val >= 0.12) & (val <= 0.82)
    if int(np.sum(wood_mask)) >= 64:
        wp = bc_s[wood_mask]
        w_luma = 0.2126 * wp[:, 0] + 0.7152 * wp[:, 1] + 0.0722 * wp[:, 2]
        # Mid-wood (35th..80th pct) avoids deepest crevices and blown highlights
        lo, hi = np.percentile(w_luma, [35, 80])
        mid_w = wp[(w_luma >= lo) & (w_luma <= hi)]
        dark_w = wp[w_luma <= np.percentile(w_luma, 30)]
        swatches["wood_rgb"] = _median_rgb_or(mid_w, (0.46, 0.30, 0.17)).tolist()
        swatches["wood_dark_rgb"] = _median_rgb_or(dark_w, (0.27, 0.17, 0.09)).tolist()
        swatches["wood_rough"] = float(np.clip(np.median(rough[wood_mask]), 0.58, 0.90))
        swatches["source_notes"].append(f"wood_from_master_px={int(np.sum(wood_mask))}")

    # 2. Forged iron cluster (low sat dark pixels OR metallic dark-mid pixels)
    iron_mask = non_gutter & (((metal >= 0.45) & (val <= 0.58)) | ((sat <= 0.22) & (val >= 0.06) & (val <= 0.38)))
    if int(np.sum(iron_mask)) >= 48:
        ip = bc_s[iron_mask]
        med_i = _median_rgb_or(ip, (0.22, 0.22, 0.24))
        # Clamp floor so forged iron stays readable instead of crushed pure black
        lum_i = float(0.2126 * med_i[0] + 0.7152 * med_i[1] + 0.0722 * med_i[2])
        if lum_i < 0.16:
            med_i = np.clip(med_i * (0.20 / max(lum_i, 0.02)), 0.14, 0.38)
        swatches["iron_rgb"] = med_i.tolist()
        swatches["iron_rough"] = float(np.clip(np.median(rough[iron_mask]), 0.32, 0.58))
        swatches["iron_metal"] = float(np.clip(max(np.median(metal[iron_mask]), 0.78), 0.72, 0.92))
        swatches["source_notes"].append(f"iron_from_master_px={int(np.sum(iron_mask))}")

    # 3. Brushed steel cluster (bright low-saturation pixels)
    steel_mask = non_gutter & (sat <= 0.20) & (val >= 0.48) & (val <= 0.92)
    if int(np.sum(steel_mask)) >= 48:
        sp = bc_s[steel_mask]
        swatches["steel_rgb"] = _median_rgb_or(sp, (0.68, 0.71, 0.75)).tolist()
        swatches["steel_rough"] = float(np.clip(np.median(rough[steel_mask]), 0.16, 0.36))
        swatches["steel_metal"] = float(np.clip(max(np.median(metal[steel_mask]), 0.85), 0.82, 0.96))
        swatches["source_notes"].append(f"steel_from_master_px={int(np.sum(steel_mask))}")

    # 3b. Natural weathered stone/masonry cluster (low saturation mid-value dielectrics, excludes metals & deep gutters)
    stone_mask = non_gutter & (metal < 0.25) & (sat <= 0.24) & (val >= 0.16) & (val <= 0.72)
    if int(np.sum(stone_mask)) >= 80:
        stp = bc_s[stone_mask]
        st_luma = 0.2126 * stp[:, 0] + 0.7152 * stp[:, 1] + 0.0722 * stp[:, 2]
        slo, shi = np.percentile(st_luma, [25, 80])
        mid_st = stp[(st_luma >= slo) & (st_luma <= shi)]
        swatches["stone_rgb"] = _median_rgb_or(mid_st, (0.38, 0.37, 0.35)).tolist()
        swatches["stone_rough"] = float(np.clip(np.median(rough[stone_mask]), 0.68, 0.96))
        swatches["source_notes"].append(f"stone_from_master_px={int(np.sum(stone_mask))}")

    # 3c. Warm matte cord/rope/straw cluster (warm yellow-tan hue 26..58 deg, mid-sat, non-metallic)
    rope_mask = non_gutter & (metal < 0.20) & (hue >= 26.0) & (hue <= 58.0) & (sat >= 0.18) & (sat <= 0.68) & (val >= 0.28) & (val <= 0.80)
    if int(np.sum(rope_mask)) >= 48:
        swatches["rope_rgb"] = _median_rgb_or(bc_s[rope_mask], (0.56, 0.44, 0.28)).tolist()
        swatches["source_notes"].append(f"rope_from_master_px={int(np.sum(rope_mask))}")

    # Optional subtle harmonization with side/front reference wood & stone warmth (when available)
    if reference_paths:
        for slot in ("left", "right", "front"):
            rp = reference_paths.get(slot)
            if rp and Path(rp).exists():
                try:
                    rgb_u8, fg, _ = extract_reference_foreground(Path(rp), erode_px=2)
                    if fg.any():
                        rhsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
                        rh = rhsv[:, :, 0].astype(np.float32) * 2.0
                        rs = rhsv[:, :, 1].astype(np.float32) / 255.0
                        rv = rhsv[:, :, 2].astype(np.float32) / 255.0
                        rw = fg & (rh >= 10.0) & (rh <= 54.0) & (rs >= 0.18) & (rv >= 0.14) & (rv <= 0.80)
                        if int(np.sum(rw)) >= 100:
                            ref_wood = _median_rgb_or(rgb_u8[rw], tuple(swatches["wood_rgb"]))
                            blended = 0.75 * np.array(swatches["wood_rgb"], dtype=np.float32) + 0.25 * ref_wood
                            swatches["wood_rgb"] = np.clip(blended, 0.10, 0.85).tolist()
                            swatches["source_notes"].append(f"wood_ref_blend={slot}")
                        rst = fg & (rs <= 0.24) & (rv >= 0.16) & (rv <= 0.74)
                        if int(np.sum(rst)) >= 120:
                            ref_st = _median_rgb_or(rgb_u8[rst], tuple(swatches["stone_rgb"]))
                            blended_st = 0.72 * np.array(swatches["stone_rgb"], dtype=np.float32) + 0.28 * ref_st
                            swatches["stone_rgb"] = np.clip(blended_st, 0.12, 0.78).tolist()
                            swatches["source_notes"].append(f"stone_ref_blend={slot}")
                        rrp = fg & (rh >= 26.0) & (rh <= 58.0) & (rs >= 0.20) & (rs <= 0.68) & (rv >= 0.30) & (rv <= 0.82)
                        if int(np.sum(rrp)) >= 64:
                            ref_rp = _median_rgb_or(rgb_u8[rrp], tuple(swatches["rope_rgb"]))
                            blended_rp = 0.65 * np.array(swatches["rope_rgb"], dtype=np.float32) + 0.35 * ref_rp
                            swatches["rope_rgb"] = np.clip(blended_rp, 0.18, 0.82).tolist()
                            swatches["source_notes"].append(f"rope_ref_blend={slot}")
                        break
                except Exception:
                    pass

    return swatches


def _save_pbr_set(
    out_dir: Path,
    name: str,
    albedo_f32: np.ndarray,
    height_f32: np.ndarray,
    rough_f32: np.ndarray,
    metal_f32: np.ndarray,
    ao_f32: np.ndarray,
    *,
    normal_strength: float = 3.2,
) -> dict[str, str]:
    alb_p = out_dir / f"{name}_base_color.png"
    nrm_p = out_dir / f"{name}_normal.png"
    orm_p = out_dir / f"{name}_orm.png"
    Image.fromarray(np.clip(np.round(albedo_f32 * 255.0), 0, 255).astype(np.uint8)).save(alb_p)
    Image.fromarray(_height_to_normal_u8(height_f32, strength=normal_strength)).save(nrm_p)
    orm = np.stack([ao_f32, rough_f32, metal_f32], axis=2)
    Image.fromarray(np.clip(np.round(orm * 255.0), 0, 255).astype(np.uint8)).save(orm_p)
    return {"base_color": str(alb_p), "normal": str(nrm_p), "orm": str(orm_p)}


def _synth_rich_wood(
    res: int,
    base_rgb: np.ndarray,
    dark_rgb: np.ndarray,
    rough_center: float,
    *,
    planks: int = 4,
    seed: int = 101,
    include_knots: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """High-resolution authentic weathered timber with organic knots, pores, plank joints & AO."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    n_warp = _tileable_fbm(res, 2, 3, octaves=4, seed=seed)
    n_med = _tileable_fbm(res, 4, 24, octaves=4, seed=seed + 7)
    n_fine = _tileable_fbm(res, 8, 96, octaves=3, seed=seed + 13)
    n_stain = _tileable_fbm(res, 4, 4, octaves=3, seed=seed + 29)

    warp = n_warp * 1.45 + 0.25 * n_med
    if include_knots:
        rng = np.random.default_rng(seed + 41)
        for _ in range(3):
            kx = float(rng.uniform(0.15, 0.85))
            ky = float(rng.uniform(0.12, 0.88))
            dx = ((xx - kx + 0.5) % 1.0) - 0.5
            dy = (((yy - ky + 0.5) % 1.0) - 0.5) * 3.4
            dist = np.sqrt(dx * dx + dy * dy + 1e-6)
            warp += 0.34 * np.exp(-dist * dist * 55.0)

    rings = 0.5 + 0.5 * np.sin((yy * 18.0 + warp * 2.15) * 2.0 * math.pi)
    rings = np.power(np.clip(rings, 0.0, 1.0), 0.72)
    pores = _tileable_fbm(res, 6, 128, octaves=2, seed=seed + 59)
    h = np.clip(0.40 * rings + 0.30 * n_med + 0.20 * n_fine + 0.10 * pores, 0.0, 1.0)

    if planks > 1:
        py = yy * float(planks)
        pid = np.floor(py) / float(planks)
        p_tone = 0.90 + 0.16 * np.sin(pid * 19.7 + 0.6)
        seam = np.abs(py - np.round(py))
        seam_m = np.clip(seam / 0.015, 0.0, 1.0)
        # Subtle edge wear darkening near plank joints
        edge_ao = 0.62 + 0.38 * seam_m
    else:
        p_tone = np.ones_like(h)
        seam_m = np.ones_like(h)
        edge_ao = np.ones_like(h)

    # Blend between dark_rgb and slightly brightened base_rgb using grain & weather stains
    hi_rgb = np.clip(base_rgb * 1.18, 0.0, 1.0)
    g_mix = np.clip(0.28 + 0.72 * h, 0.0, 1.0)[:, :, None]
    col = dark_rgb[None, None, :] * (1.0 - g_mix) + hi_rgb[None, None, :] * g_mix
    stain = (0.86 + 0.26 * n_stain)[:, :, None]
    col = np.clip(col * stain * p_tone[:, :, None] * edge_ao[:, :, None], 0.0, 1.0)

    ao = np.clip((0.72 + 0.28 * h) * (0.58 + 0.42 * seam_m), 0.35, 1.0)
    rough = np.clip(rough_center + 0.18 * (0.55 - h) + 0.08 * (1.0 - n_stain), 0.50, 0.95)
    metal = np.zeros((res, res), dtype=np.float32)
    return col.astype(np.float32), (h * seam_m).astype(np.float32), rough.astype(np.float32), metal, ao.astype(np.float32)


def generate_harmonized_component_textures(
    source_glb_path: str | Path,
    out_dir: str | Path,
    *,
    reference_paths: dict[str, Path] | None = None,
    resolution: int = 1024,
) -> dict[str, Any]:
    """Generate master-harmonized 1K/2K PBR texture sets for fidelity modular components."""
    d = Path(out_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    res = int(max(512, min(2048, resolution)))
    sw = extract_master_material_swatches(source_glb_path, reference_paths=reference_paths)

    wood_b = np.array(sw["wood_rgb"], dtype=np.float32)
    wood_d = np.array(sw["wood_dark_rgb"], dtype=np.float32)
    wood_r = float(sw["wood_rough"])
    iron_b = np.array(sw["iron_rgb"], dtype=np.float32)
    iron_r = float(sw["iron_rough"])
    iron_m = float(sw["iron_metal"])
    steel_b = np.array(sw["steel_rgb"], dtype=np.float32)
    steel_r = float(sw["steel_rough"])
    steel_m = float(sw["steel_metal"])
    stone_b = np.array(sw["stone_rgb"], dtype=np.float32)
    stone_r = float(sw.get("stone_rough", 0.84))
    rope_b = np.array(sw.get("rope_rgb", [0.56, 0.44, 0.28]), dtype=np.float32)

    manifest: dict[str, dict[str, str]] = {}

    # 1. Wheel / structural oak (no plank cuts so spokes/felloe wrap cleanly with continuous grain!)
    col, h, r, m, ao = _synth_rich_wood(res, wood_b, wood_d, wood_r, planks=1, seed=101, include_knots=True)
    manifest["wheel_wood"] = _save_pbr_set(d, "wheel_wood", col, h, r, m, ao, normal_strength=4.2)

    # 2. Planked clean wood (for repaired tabletops, shelf patches & drawer bottoms)
    col_p, h_p, r_p, m_p, ao_p = _synth_rich_wood(res, wood_b, wood_d, wood_r, planks=4, seed=202, include_knots=True)
    manifest["wood"] = _save_pbr_set(d, "wood", col_p, h_p, r_p, m_p, ao_p, normal_strength=4.0)

    # 3. Dark aged interior wood (for axle cores, drawer interiors & recessed cavities)
    col_d, h_d, r_d, m_d, ao_d = _synth_rich_wood(
        res,
        np.clip(wood_d * 1.08, 0.06, 0.7),
        np.clip(wood_d * 0.58, 0.03, 0.45),
        min(0.92, wood_r + 0.06),
        planks=3,
        seed=303,
        include_knots=False,
    )
    manifest["wood_dark"] = _save_pbr_set(d, "wood_dark", col_d, h_d, r_d, m_d, ao_d, normal_strength=3.6)

    # 4. Forged hammered iron (rims, rivets, hub bands, brackets, straps)
    fi_macro = _tileable_fbm(res, 8, 8, octaves=4, seed=401)
    fi_pit = _tileable_fbm(res, 28, 28, octaves=3, seed=409)
    fi_scuff = _tileable_fbm(res, 16, 4, octaves=3, seed=419)
    fi_h = np.clip(0.50 * fi_macro + 0.32 * fi_pit + 0.18 * fi_scuff, 0.0, 1.0)
    # Subtle warm rust/dust speckles in pits
    rust_m = np.clip((0.36 - fi_macro) / 0.20, 0.0, 1.0) * np.clip((fi_pit - 0.52) / 0.22, 0.0, 1.0)
    rust_col = np.array([0.36, 0.18, 0.08], dtype=np.float32)
    fi_col = iron_b[None, None, :] * (0.68 + 0.62 * fi_h[:, :, None])
    fi_col = fi_col * (1.0 - 0.35 * rust_m[:, :, None]) + rust_col[None, None, :] * (0.35 * rust_m[:, :, None])
    fi_col = np.clip(fi_col, 0.0, 1.0)
    fi_r = np.clip(iron_r + 0.22 * (1.0 - fi_h) + 0.20 * rust_m, 0.28, 0.78)
    fi_m = np.clip(iron_m * (1.0 - 0.45 * rust_m), 0.35, 0.94)
    fi_ao = np.clip(0.74 + 0.26 * fi_h, 0.48, 1.0)
    manifest["forged_iron"] = _save_pbr_set(d, "forged_iron", fi_col, fi_h, fi_r, fi_m, fi_ao, normal_strength=4.5)

    # 5. Longitudinal brushed forged steel (sword blades)
    bs_streak = _tileable_fbm(res, 64, 4, octaves=3, seed=501)
    bs_macro = _tileable_fbm(res, 6, 8, octaves=3, seed=509)
    bs_h = np.clip(0.72 * bs_streak + 0.28 * bs_macro, 0.0, 1.0)
    bs_col = np.clip(steel_b[None, None, :] * (0.86 + 0.24 * bs_h[:, :, None]), 0.0, 1.0)
    bs_r = np.clip(steel_r + 0.14 * (0.6 - bs_h), 0.10, 0.38)
    bs_m = np.full((res, res), steel_m, dtype=np.float32)
    bs_ao = np.clip(0.90 + 0.10 * bs_h, 0.75, 1.0)
    manifest["brushed_steel"] = _save_pbr_set(d, "brushed_steel", bs_col, bs_h, bs_r, bs_m, bs_ao, normal_strength=1.6)

    # 6. Master-harmonized weathered stone (preserves natural RGB tint + crevice/moss variation!)
    st_macro = _tileable_fbm(res, 10, 10, octaves=5, seed=601)
    st_speck = _tileable_fbm(res, 36, 36, octaves=3, seed=613)
    st_moss = _tileable_fbm(res, 6, 6, octaves=4, seed=629)
    st_h = np.clip(0.58 * st_macro + 0.42 * st_speck, 0.0, 1.0)
    st_base = np.clip(stone_b, 0.16, 0.68)
    moss_m = np.clip((st_moss - 0.60) / 0.22, 0.0, 1.0) * np.clip((0.58 - st_h) / 0.30, 0.0, 1.0)
    moss_col = np.array([0.24, 0.29, 0.17], dtype=np.float32)
    st_col = st_base[None, None, :] * (0.64 + 0.64 * st_h[:, :, None])
    st_col = st_col * (1.0 - 0.42 * moss_m[:, :, None]) + moss_col[None, None, :] * (0.42 * moss_m[:, :, None])
    st_col = np.clip(st_col, 0.0, 1.0)
    st_r = np.clip(stone_r + 0.18 * (0.6 - st_h) + 0.08 * moss_m, 0.64, 0.97)
    st_m = np.zeros((res, res), dtype=np.float32)
    st_ao = np.clip(0.66 + 0.34 * st_h, 0.44, 1.0)
    manifest["stone"] = _save_pbr_set(d, "stone", st_col, st_h, st_r, st_m, st_ao, normal_strength=4.8)

    # 7. Antique brass / leather / parchment at harmonized resolution (512 or 1024)
    br_h = _tileable_fbm(res, 8, 8, octaves=4, seed=701)
    br_col = np.clip(np.array([0.78, 0.58, 0.22], dtype=np.float32)[None, None, :] * (0.76 + 0.40 * br_h[:, :, None]), 0.0, 1.0)
    manifest["brass_gold"] = _save_pbr_set(d, "brass_gold", br_col, br_h, np.clip(0.22 + 0.18 * (1.0 - br_h), 0.16, 0.44), np.full((res, res), 0.90, dtype=np.float32), np.clip(0.84 + 0.16 * br_h, 0.65, 1.0), normal_strength=2.2)

    lt_h = _tileable_fbm(res, 20, 20, octaves=4, seed=801)
    lt_col = np.clip(np.array([0.30, 0.16, 0.09], dtype=np.float32)[None, None, :] * (0.74 + 0.44 * lt_h[:, :, None]), 0.0, 1.0)
    manifest["leather"] = _save_pbr_set(d, "leather", lt_col, lt_h, np.clip(0.56 + 0.20 * (1.0 - lt_h), 0.46, 0.84), np.zeros((res, res), dtype=np.float32), np.clip(0.80 + 0.20 * lt_h, 0.60, 1.0), normal_strength=3.0)

    pa_h = _tileable_fbm(res, 10, 10, octaves=4, seed=901)
    pa_col = np.clip(np.array([0.87, 0.79, 0.61], dtype=np.float32)[None, None, :] * (0.86 + 0.22 * pa_h[:, :, None]), 0.0, 1.0)
    manifest["parchment"] = _save_pbr_set(d, "parchment", pa_col, pa_h, np.clip(0.82 + 0.12 * (1.0 - pa_h), 0.76, 0.96), np.zeros((res, res), dtype=np.float32), np.clip(0.90 + 0.10 * pa_h, 0.78, 1.0), normal_strength=1.5)

    # 8. Twisted hemp rope (high-frequency diagonal fibers, matte dielectric R=0.88–0.96)
    yy_r, xx_r = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    rp_twist = 0.5 + 0.5 * np.sin((xx_r * 26.0 + yy_r * 14.0) * 2.0 * math.pi)
    rp_fib = _tileable_fbm(res, 32, 8, octaves=3, seed=1001)
    rp_h = np.clip(0.55 * rp_twist + 0.45 * rp_fib, 0.0, 1.0)
    rp_base = np.clip(rope_b, 0.24, 0.78)
    rp_col = np.clip(rp_base[None, None, :] * (0.64 + 0.60 * rp_h[:, :, None]), 0.0, 1.0)
    manifest["rope"] = _save_pbr_set(d, "rope", rp_col, rp_h, np.clip(0.86 + 0.10 * (1.0 - rp_h), 0.80, 0.97), np.zeros((res, res), dtype=np.float32), np.clip(0.72 + 0.28 * rp_h, 0.46, 1.0), normal_strength=4.6)

    # 9. Woven matte fabric, painted wood/enamel & mossy organic surfaces
    fb_warp = 0.5 + 0.5 * np.sin(xx_r * 64.0 * 2.0 * math.pi)
    fb_weft = 0.5 + 0.5 * np.sin(yy_r * 64.0 * 2.0 * math.pi)
    fb_h = np.clip(0.45 * (fb_warp * 0.5 + fb_weft * 0.5) + 0.55 * _tileable_fbm(res, 12, 12, octaves=3, seed=1101), 0.0, 1.0)
    fb_col = np.clip(np.array([0.56, 0.51, 0.44], dtype=np.float32)[None, None, :] * (0.78 + 0.36 * fb_h[:, :, None]), 0.0, 1.0)
    manifest["fabric"] = _save_pbr_set(d, "fabric", fb_col, fb_h, np.clip(0.84 + 0.12 * (1.0 - fb_h), 0.78, 0.96), np.zeros((res, res), dtype=np.float32), np.clip(0.80 + 0.20 * fb_h, 0.58, 1.0), normal_strength=2.4)

    pt_h = _tileable_fbm(res, 10, 10, octaves=4, seed=1201)
    pt_col = np.clip(np.array([0.32, 0.42, 0.48], dtype=np.float32)[None, None, :] * (0.86 + 0.24 * pt_h[:, :, None]), 0.0, 1.0)
    manifest["painted"] = _save_pbr_set(d, "painted", pt_col, pt_h, np.clip(0.40 + 0.18 * (1.0 - pt_h), 0.30, 0.65), np.zeros((res, res), dtype=np.float32), np.clip(0.88 + 0.12 * pt_h, 0.70, 1.0), normal_strength=1.4)

    og_h = _tileable_fbm(res, 18, 18, octaves=4, seed=1301)
    og_col = np.clip(np.array([0.28, 0.37, 0.20], dtype=np.float32)[None, None, :] * (0.72 + 0.48 * og_h[:, :, None]), 0.0, 1.0)
    manifest["organic"] = _save_pbr_set(d, "organic", og_col, og_h, np.clip(0.72 + 0.18 * (1.0 - og_h), 0.60, 0.92), np.zeros((res, res), dtype=np.float32), np.clip(0.74 + 0.26 * og_h, 0.50, 1.0), normal_strength=3.2)

    meta = {"resolution": res, "swatches": sw, "sets": manifest}
    (d / "texture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (d / "harmonization_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
