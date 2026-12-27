"""Species-aware procedural eye textures & 3D orbital painted-eye erasure (R3-B).

Eliminates two known R1/R2-B failure modes:
  1. White sclera on reptilian/creature eyes (dark sclera + full-aperture fiery iris & vertical slit pupil).
  2. Duplicate painted eyes left behind on surrounding facial albedo after adding 3D movable eyeballs.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from forge3d.anatomy.schemas import EyeAnatomySpec


def generate_species_eye_textures(
    spec: EyeAnatomySpec,
    out_dir: str | Path,
    *,
    texture_size: int = 512,
) -> dict[str, str]:
    """Generate procedural base_color, packed ORM (AO=1.0, glossy cornea), and flat tangent normal PNGs."""
    od = Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    sz = int(texture_size)

    us = (np.arange(sz, dtype=np.float32) + 0.5) / float(sz)
    vs = (np.arange(sz, dtype=np.float32) + 0.5) / float(sz)
    uu, vv = np.meshgrid(us, vs)
    lon = (uu - 0.5) * 2.0 * math.pi
    lat = (0.5 - vv) * math.pi
    ang = np.arccos(np.clip(np.cos(lat) * np.cos(lon), -1.0, 1.0))
    r_norm = ang / (math.pi * 0.5)  # 0 at pupil center, 1 at equator

    dx = np.cos(lat) * np.sin(lon)
    dy = np.sin(lat)
    theta = np.arctan2(dy, dx)

    sclera = np.asarray(spec.sclera_rgb, dtype=np.float32) / 255.0
    iris_in = np.asarray(spec.iris_rgb, dtype=np.float32) / 255.0
    iris_out = np.asarray(spec.iris_outer_rgb, dtype=np.float32) / 255.0

    # Gentle radial shadowing toward rear pole so socket corners stay grounded
    scl_shade = np.clip(1.0 - 0.35 * np.clip(r_norm - 0.45, 0.0, 1.5), 0.45, 1.0)
    col = sclera[None, None, :] * scl_shade[:, :, None]

    # Add subtle natural corner vascular warmth only for realistic human sclera
    if spec.species_preset == "human_realistic":
        edge_warm = np.clip((r_norm - 0.58) / 0.42, 0.0, 1.0)
        warm_tint = np.array([0.86, 0.72, 0.68], dtype=np.float32)
        col = col * (1.0 - 0.35 * edge_warm[:, :, None]) + warm_tint[None, None, :] * (0.35 * edge_warm[:, :, None])

    ir_r = float(spec.iris_radius_frac)
    t_ir = np.clip(r_norm / max(1e-4, ir_r), 0.0, 1.0)

    # Multi-frequency organic radial iris striations + golden inner ring
    fibers = (
        0.86
        + 0.10 * np.sin(theta * 34.0 + 0.8 * np.sin(theta * 11.0)) * np.cos(t_ir * 4.5)
        + 0.07 * np.sin(theta * 17.0 - t_ir * 6.0)
    )
    if spec.species_preset == "reptilian_slit":
        # Hot bright amber-gold near pupil transitioning to fiery burnt orange at rim
        iris_col = (
            iris_in[None, None, :] * (1.0 - t_ir[:, :, None] ** 1.45)
            + iris_out[None, None, :] * (t_ir[:, :, None] ** 1.45)
        ) * fibers[:, :, None]
        inner_glow = np.exp(-((t_ir - 0.24) / 0.18) ** 2) * 0.22
        iris_col = np.clip(iris_col + np.array([1.0, 0.78, 0.22], dtype=np.float32)[None, None, :] * inner_glow[:, :, None], 0.0, 1.0)
    else:
        iris_col = (
            iris_in[None, None, :] * (1.0 - t_ir[:, :, None] ** 1.25)
            + iris_out[None, None, :] * (t_ir[:, :, None] ** 1.25)
        ) * fibers[:, :, None]
        inner_ring = np.exp(-((t_ir - 0.42) / 0.10) ** 2) * 0.16
        iris_col = np.clip(iris_col + np.array([0.85, 0.78, 0.60], dtype=np.float32)[None, None, :] * inner_ring[:, :, None], 0.0, 1.0)

    # Crisp dark limbal ring framing the outer iris border
    limbal = np.exp(-((r_norm - ir_r) / 0.055) ** 2)
    iris_mask = np.clip((ir_r - r_norm) / 0.025 + 0.5, 0.0, 1.0)
    col = col * (1.0 - iris_mask[:, :, None]) + iris_col * iris_mask[:, :, None]
    col *= (1.0 - 0.78 * limbal[:, :, None])

    pu_r = float(spec.pupil_radius_frac)
    if spec.pupil_shape == "vertical_slit":
        front_hemi = np.cos(lat) * np.cos(lon) > 0.0
        # Narrow diamond/cat slit pupil spanning ~84% of iris height
        slit_x = dx / max(1e-4, pu_r * 0.34)
        slit_y = dy / max(1e-4, ir_r * 0.80)
        # Taper slit cleanly toward pointed top/bottom tips
        taper = np.clip(1.0 - 0.55 * (slit_y ** 2), 0.18, 1.0)
        slit_d = np.sqrt((slit_x / taper) ** 2 + slit_y ** 2)
        pupil_mask = np.where(front_hemi, np.clip((1.0 - slit_d) / 0.15 + 0.5, 0.0, 1.0), 0.0)
    else:
        pupil_mask = np.clip((pu_r - r_norm) / 0.025 + 0.5, 0.0, 1.0)

    col = col * (1.0 - pupil_mask[:, :, None]) + np.array([0.015, 0.012, 0.016], dtype=np.float32)[None, None, :] * pupil_mask[:, :, None]

    # Subtle corneal specular glint only as a gentle catchlight fallback (real PBR reflection does the rest)
    glint_d = np.sqrt((dx - 0.10) ** 2 + (dy - 0.13) ** 2)
    glint = np.exp(-(glint_d / 0.042) ** 2) * 0.28
    col = np.clip(col + glint[:, :, None], 0.0, 1.0)

    bc_u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    # ORM: R=AO (255 = unoccluded crisp eye), G=Roughness (glossy cornea), B=Metallic (0)
    orm_u8 = np.empty((sz, sz, 3), dtype=np.uint8)
    orm_u8[:, :, 0] = 255
    orm_u8[:, :, 1] = int(np.clip(round(float(spec.cornea_roughness) * 255.0), 6, 255))
    orm_u8[:, :, 2] = 0
    nrm_u8 = np.full((sz, sz, 3), (128, 128, 255), dtype=np.uint8)

    bc_p = od / "eye_base_color.png"
    orm_p = od / "eye_orm.png"
    nrm_p = od / "eye_normal.png"
    Image.fromarray(bc_u8).save(str(bc_p))
    Image.fromarray(orm_u8).save(str(orm_p))
    Image.fromarray(nrm_u8).save(str(nrm_p))

    # Also generate glTF/Godot-exportable scaled/pored eyelid textures matching the asset's skin
    lid_sz = 256
    lid_base = np.asarray(spec.eyelid_base_rgb, dtype=np.float32) / 255.0
    rng = np.random.default_rng(42)
    if spec.species_preset == "reptilian_slit":
        # Seamless cellular Voronoi-like reptilian micro-scales
        n_pts = 160
        pts_x = rng.uniform(0.0, 1.0, n_pts).astype(np.float32)
        pts_y = rng.uniform(0.0, 1.0, n_pts).astype(np.float32)
        gx, gy = np.meshgrid(
            (np.arange(lid_sz, dtype=np.float32) + 0.5) / float(lid_sz),
            (np.arange(lid_sz, dtype=np.float32) + 0.5) / float(lid_sz),
        )
        d_min = np.full((lid_sz, lid_sz), 10.0, dtype=np.float32)
        for px, py in zip(pts_x, pts_y):
            ddx = np.abs(gx - px)
            ddy = np.abs(gy - py)
            ddx = np.minimum(ddx, 1.0 - ddx)
            ddy = np.minimum(ddy, 1.0 - ddy)
            d_min = np.minimum(d_min, np.sqrt(ddx * ddx + ddy * ddy))
        height = np.clip(1.0 - d_min / max(1e-4, float(np.percentile(d_min, 96))), 0.0, 1.0)
        height = height ** 0.72
        shade = 0.62 + 0.44 * height
        rough_base = 0.56
        nrm_strength = 3.2
    else:
        # Subtle human skin pore micro-relief
        noise = rng.normal(0.5, 0.14, (lid_sz, lid_sz)).astype(np.float32)
        height = cv2.GaussianBlur(np.clip(noise, 0.0, 1.0), (5, 5), 1.2)
        shade = 0.90 + 0.16 * height
        rough_base = 0.48
        nrm_strength = 0.8

    lid_bc = np.clip(lid_base[None, None, :] * shade[:, :, None] * 255.0, 0, 255).astype(np.uint8)
    lid_orm = np.empty((lid_sz, lid_sz, 3), dtype=np.uint8)
    lid_orm[:, :, 0] = np.clip(np.round((0.76 + 0.24 * height) * 255.0), 0, 255).astype(np.uint8)
    lid_orm[:, :, 1] = np.clip(np.round((rough_base + 0.12 * (1.0 - height)) * 255.0), 0, 255).astype(np.uint8)
    lid_orm[:, :, 2] = 0
    # OpenGL tangent normal (+Y up)
    dx_h = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * nrm_strength
    dy_h = -cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * nrm_strength
    dz_h = np.ones_like(height)
    n_len = np.maximum(np.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h), 1e-6)
    lid_nrm = np.stack([
        np.clip(np.round((dx_h / n_len * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((dy_h / n_len * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((dz_h / n_len * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=2).astype(np.uint8)
    lbc_p = od / "eyelid_base_color.png"
    lorm_p = od / "eyelid_orm.png"
    lnrm_p = od / "eyelid_normal.png"
    Image.fromarray(lid_bc).save(str(lbc_p))
    Image.fromarray(lid_orm).save(str(lorm_p))
    Image.fromarray(lid_nrm).save(str(lnrm_p))

    return {
        "base_color": str(bc_p),
        "orm": str(orm_p),
        "normal_tangent": str(nrm_p),
        "eyelid_base_color": str(lbc_p),
        "eyelid_orm": str(lorm_p),
        "eyelid_normal_tangent": str(lnrm_p),
    }


def erase_painted_eyes_from_albedo(
    albedo_png_path: str | Path,
    pos_ws_bl: np.ndarray,
    island_mask: np.ndarray,
    eye_spec: EyeAnatomySpec,
    output_png_path: str | Path,
    *,
    erase_radius_ratio: float = 1.95,
    vivid_orange_boost_ratio: float = 3.65,
) -> dict[str, int | float | str]:
    """Erase old projected painted eyes around 3D orbital cavities using Telea inpainting.

    Strictly operates in 3D world space around `left_center_bl` and `right_center_bl`, so
    unrelated vivid accents elsewhere on the asset (gold buckles, amber gems, copper armor)
    are 100% untouched.
    """
    with Image.open(Path(albedo_png_path).resolve()) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    if pos_ws_bl.shape[:2] != (h, w):
        raise ValueError(f"Position buffer shape {pos_ws_bl.shape[:2]} does not match albedo {(h, w)}.")

    r_base = float(eye_spec.eyeball_radius) * float(erase_radius_ratio)
    r_vivid = float(eye_spec.eyeball_radius) * float(vivid_orange_boost_ratio)
    lc = np.asarray(eye_spec.left_center_bl, dtype=np.float32)
    rc = np.asarray(eye_spec.right_center_bl, dtype=np.float32)

    valid = island_mask.astype(bool)
    dl = np.linalg.norm(pos_ws_bl - lc[None, None, :], axis=2)
    dr = np.linalg.norm(pos_ws_bl - rc[None, None, :], axis=2)
    d_min = np.minimum(dl, dr)

    # Catch saturated iris pixels AND stray dark pupil specks spilling past the socket rim
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    is_warm_vivid = (hsv[:, :, 1] > 52) & (hsv[:, :, 2] > 42) & ((hsv[:, :, 0] < 44) | (hsv[:, :, 0] > 168))
    is_dark_pupil_speck = (hsv[:, :, 2] < 38) & (d_min <= r_base * 1.15)
    mask = valid & ((d_min <= r_base) | ((d_min <= r_vivid) & is_warm_vivid) | is_dark_pupil_speck)
    erased_px = int(np.sum(mask))

    if erased_px > 0:
        # Sample median neutral facial scale color from clean surrounding ring outside mask
        ring = valid & (~mask) & (d_min > r_base) & (d_min <= r_base * 1.75) & (~is_warm_vivid)
        if int(np.sum(ring)) >= 12:
            fill_rgb = np.median(rgb[ring], axis=0).astype(np.uint8)
        else:
            fill_rgb = np.asarray(eye_spec.eyelid_base_rgb, dtype=np.uint8)

        # Dilate mask slightly to wipe soft iris/eyeliner bleed edges
        m_u8 = (mask.astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m_u8 = cv2.dilate(m_u8, kernel, iterations=1) & (valid.astype(np.uint8) * 255)
        erased_px = int(np.sum(m_u8 > 0))

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, m_u8, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
        rgb_out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        # Blend subtly toward median neutral scale inside socket core (eliminates orange/black specks)
        deep = valid & (d_min <= r_base * 0.92)
        if deep.any():
            rgb_out[deep] = np.clip(
                0.45 * rgb_out[deep].astype(np.float32) + 0.55 * fill_rgb[None, :].astype(np.float32),
                0,
                255,
            ).astype(np.uint8)
    else:
        rgb_out = rgb

    out_p = Path(output_png_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_out).save(str(out_p))
    return {
        "output_path": str(out_p),
        "erased_pixels": erased_px,
        "erase_radius_m": round(r_base, 5),
        "vivid_radius_m": round(r_vivid, 5),
    }
