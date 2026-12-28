"""Compact tileable procedural PBR texture generator (NumPy/PIL, zero external downloads).

Generates 512x512 seamless PBR texture sets (`<kind>_base_color.png`, `<kind>_normal.png`,
`<kind>_orm.png` where R=AO, G=Roughness, B=Metallic) so modular components look rich and
tactile in Blender 5.2 and Godot 4.7.2 without wasting 2K/4K VRAM on every small part.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _tileable_fbm(res: int, freq_x: int, freq_y: int, octaves: int = 4, seed: int = 42) -> np.ndarray:
    """Fast periodic seamless 2D fBM noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, res, endpoint=False),
        np.linspace(0.0, 2.0 * math.pi, res, endpoint=False),
        indexing="ij",
    )
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for oi in range(octaves):
        fx = max(1, freq_x * (2 ** oi))
        fy = max(1, freq_y * (2 ** oi))
        # Tileable low-res random grid upsampled smoothly via FFT/bilinear wrap
        grid = rng.standard_normal((fy, fx)).astype(np.float32)
        # Upsample cleanly using periodic bilinear interpolation
        gx = (np.arange(res, dtype=np.float32) / res) * fx
        gy = (np.arange(res, dtype=np.float32) / res) * fy
        x0 = np.floor(gx).astype(np.int32) % fx
        y0 = np.floor(gy).astype(np.int32) % fy
        x1 = (x0 + 1) % fx
        y1 = (y0 + 1) % fy
        tx = (gx - np.floor(gx))[None, :]
        ty = (gy - np.floor(gy))[:, None]
        # Smoothstep
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)
        n = (
            grid[y0[:, None], x0[None, :]] * (1 - tx) * (1 - ty)
            + grid[y0[:, None], x1[None, :]] * tx * (1 - ty)
            + grid[y1[:, None], x0[None, :]] * (1 - tx) * ty
            + grid[y1[:, None], x1[None, :]] * tx * ty
        )
        acc += amp * n
        norm += amp
        amp *= 0.52
    out = acc / max(norm, 1e-6)
    out = (out - out.min()) / max(out.max() - out.min(), 1e-6)
    return out.astype(np.float32)


def _height_to_normal_u8(height: np.ndarray, strength: float = 2.4) -> np.ndarray:
    """Convert periodic height field [0, 1] -> OpenGL Y+ tangent-space normal RGB uint8."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy  # OpenGL Y+ tangent normal
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=2)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _save_set(
    out_dir: Path,
    name: str,
    albedo_f32: np.ndarray,
    height_f32: np.ndarray,
    rough_f32: np.ndarray,
    metal_f32: np.ndarray,
    ao_f32: np.ndarray,
    *,
    normal_strength: float = 2.4,
) -> dict[str, str]:
    alb_p = out_dir / f"{name}_base_color.png"
    nrm_p = out_dir / f"{name}_normal.png"
    orm_p = out_dir / f"{name}_orm.png"
    Image.fromarray(np.clip(np.round(albedo_f32 * 255.0), 0, 255).astype(np.uint8)).save(alb_p)
    Image.fromarray(_height_to_normal_u8(height_f32, strength=normal_strength)).save(nrm_p)
    orm = np.stack([ao_f32, rough_f32, metal_f32], axis=2)
    Image.fromarray(np.clip(np.round(orm * 255.0), 0, 255).astype(np.uint8)).save(orm_p)
    return {"base_color": str(alb_p), "normal": str(nrm_p), "orm": str(orm_p)}


def ensure_modular_texture_library(
    out_dir: str | Path,
    *,
    resolution: int = 512,
    wood_tint_rgb: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Generate compact seamless PBR sets for all modular material families (idempotent)."""
    d = Path(out_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    res = int(resolution)
    manifest: dict[str, dict[str, str]] = {}

    yy, xx = np.meshgrid(np.linspace(0, 1, res, endpoint=False), np.linspace(0, 1, res, endpoint=False), indexing="ij")

    # 1. Warm oak wood grain (straight authentic timber fibers + subtle plank variation)
    w_base = np.array(wood_tint_rgb if wood_tint_rgb is not None else (0.62, 0.38, 0.18), dtype=np.float32)
    n_warp = _tileable_fbm(res, 2, 2, octaves=3, seed=11)
    n_fine = _tileable_fbm(res, 3, 40, octaves=3, seed=17)
    rings = 0.5 + 0.5 * np.sin((yy * 22.0 + n_warp * 1.65) * 2.0 * math.pi)
    wood_h = np.clip(0.50 * rings + 0.50 * n_fine, 0.0, 1.0)
    # Subtle horizontal plank variation
    plank_id = np.floor(yy * 4.0) / 4.0
    plank_tone = 0.90 + 0.14 * np.sin(plank_id * 17.3 + 0.4)
    plank_seam = np.abs((yy * 4.0) - np.round(yy * 4.0))
    seam_mask = np.clip(plank_seam / 0.018, 0.0, 1.0)
    wood_col = np.clip(w_base[None, None, :] * (0.72 + 0.44 * wood_h[:, :, None]) * plank_tone[:, :, None] * (0.62 + 0.38 * seam_mask[:, :, None]), 0.0, 1.0)
    wood_ao = np.clip(0.76 + 0.24 * seam_mask * (0.85 + 0.15 * wood_h), 0.35, 1.0)
    wood_r = np.clip(0.70 + 0.18 * (1.0 - wood_h), 0.56, 0.94)
    wood_m = np.zeros((res, res), dtype=np.float32)
    manifest["wood"] = _save_set(d, "wood", wood_col, wood_h * seam_mask, wood_r, wood_m, wood_ao, normal_strength=2.6)

    # 2. Dark structural timber
    wd_col = np.clip(wood_col * np.array([0.66, 0.62, 0.58], dtype=np.float32)[None, None, :], 0.0, 1.0)
    manifest["wood_dark"] = _save_set(d, "wood_dark", wd_col, wood_h * seam_mask, np.clip(wood_r + 0.06, 0.62, 0.96), wood_m, wood_ao, normal_strength=2.8)

    # 3. Hammered forged iron (readable dark slate metallic tone so brackets & rivets pop)
    fi_h = _tileable_fbm(res, 10, 10, octaves=4, seed=23)
    fi_pit = _tileable_fbm(res, 24, 24, octaves=3, seed=29)
    fi_mix = np.clip(0.62 * fi_h + 0.38 * fi_pit, 0.0, 1.0)
    fi_col = np.clip(np.array([0.32, 0.33, 0.36], dtype=np.float32)[None, None, :] * (0.72 + 0.52 * fi_mix[:, :, None]), 0.0, 1.0)
    fi_r = np.clip(0.32 + 0.24 * (1.0 - fi_mix), 0.26, 0.62)
    fi_m = np.full((res, res), 0.84, dtype=np.float32)
    fi_ao = np.clip(0.80 + 0.20 * fi_mix, 0.58, 1.0)
    manifest["forged_iron"] = _save_set(d, "forged_iron", fi_col, fi_mix, fi_r, fi_m, fi_ao, normal_strength=3.0)

    # 4. Brushed steel (longitudinal vertical weapon grain matching blade UV!)
    bs_streak = _tileable_fbm(res, 48, 4, octaves=3, seed=37)
    bs_macro = _tileable_fbm(res, 6, 6, octaves=3, seed=41)
    bs_mix = np.clip(0.72 * bs_streak + 0.28 * bs_macro, 0.0, 1.0)
    bs_col = np.clip(np.array([0.78, 0.81, 0.85], dtype=np.float32)[None, None, :] * (0.88 + 0.22 * bs_mix[:, :, None]), 0.0, 1.0)
    bs_r = np.clip(0.14 + 0.14 * (1.0 - bs_mix), 0.10, 0.34)
    bs_m = np.full((res, res), 0.92, dtype=np.float32)
    bs_ao = np.clip(0.92 + 0.08 * bs_mix, 0.78, 1.0)
    manifest["brushed_steel"] = _save_set(d, "brushed_steel", bs_col, bs_mix, bs_r, bs_m, bs_ao, normal_strength=1.2)

    # 5. Burnished antique brass
    br_h = _tileable_fbm(res, 8, 8, octaves=4, seed=53)
    br_col = np.clip(np.array([0.78, 0.58, 0.22], dtype=np.float32)[None, None, :] * (0.76 + 0.38 * br_h[:, :, None]), 0.0, 1.0)
    br_r = np.clip(0.22 + 0.18 * (1.0 - br_h), 0.16, 0.44)
    br_m = np.full((res, res), 0.90, dtype=np.float32)
    br_ao = np.clip(0.84 + 0.16 * br_h, 0.65, 1.0)
    manifest["brass_gold"] = _save_set(d, "brass_gold", br_col, br_h, br_r, br_m, br_ao, normal_strength=1.8)

    # 6. Pebbled dark leather
    lt_h = _tileable_fbm(res, 18, 18, octaves=4, seed=61)
    lt_col = np.clip(np.array([0.32, 0.17, 0.09], dtype=np.float32)[None, None, :] * (0.74 + 0.42 * lt_h[:, :, None]), 0.0, 1.0)
    lt_r = np.clip(0.56 + 0.20 * (1.0 - lt_h), 0.46, 0.84)
    lt_m = np.zeros((res, res), dtype=np.float32)
    lt_ao = np.clip(0.80 + 0.20 * lt_h, 0.60, 1.0)
    manifest["leather"] = _save_set(d, "leather", lt_col, lt_h, lt_r, lt_m, lt_ao, normal_strength=2.5)

    # 7. Speckled carved granite stone
    st_h = _tileable_fbm(res, 12, 12, octaves=5, seed=71)
    st_col = np.clip(np.array([0.32, 0.33, 0.35], dtype=np.float32)[None, None, :] * (0.70 + 0.50 * st_h[:, :, None]), 0.0, 1.0)
    st_r = np.clip(0.76 + 0.16 * (1.0 - st_h), 0.68, 0.96)
    st_m = np.zeros((res, res), dtype=np.float32)
    st_ao = np.clip(0.76 + 0.24 * st_h, 0.55, 1.0)
    manifest["stone"] = _save_set(d, "stone", st_col, st_h, st_r, st_m, st_ao, normal_strength=3.0)

    # 8. Aged parchment with subtle fiber & warm tone
    pa_h = _tileable_fbm(res, 8, 8, octaves=4, seed=83)
    pa_col = np.clip(np.array([0.88, 0.80, 0.62], dtype=np.float32)[None, None, :] * (0.86 + 0.20 * pa_h[:, :, None]), 0.0, 1.0)
    pa_r = np.clip(0.82 + 0.12 * (1.0 - pa_h), 0.76, 0.96)
    pa_m = np.zeros((res, res), dtype=np.float32)
    pa_ao = np.clip(0.90 + 0.10 * pa_h, 0.78, 1.0)
    manifest["parchment"] = _save_set(d, "parchment", pa_col, pa_h, pa_r, pa_m, pa_ao, normal_strength=1.2)

    (d / "texture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"dir": str(d), "resolution": res, "materials": manifest}
