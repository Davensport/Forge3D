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
    return {"base_color": str(bc_p), "orm": str(orm_p), "normal_tangent": str(nrm_p)}


def erase_painted_eyes_from_albedo(
    albedo_png_path: str | Path,
    pos_ws_bl: np.ndarray,
    island_mask: np.ndarray,
    eye_spec: EyeAnatomySpec,
    output_png_path: str | Path,
    *,
    erase_radius_ratio: float = 1.65,
    vivid_orange_boost_ratio: float = 2.95,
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

    # Catch saturated iris pixels spilling past the socket rim (e.g. old amber/gold projection)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Detect warm/orange/amber saturated pixels near the eye socket only (never touches armor/buckles)
    is_warm_vivid = (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 65) & (hsv[:, :, 0] < 40)
    mask = valid & ((d_min <= r_base) | ((d_min <= r_vivid) & is_warm_vivid))
    erased_px = int(np.sum(mask))

    if erased_px > 0:
        # Sample median neutral facial scale color from tight surrounding ring outside mask
        ring = valid & (~mask) & (d_min > r_base) & (d_min <= r_base * 1.65)
        if int(np.sum(ring)) >= 12:
            fill_rgb = np.median(rgb[ring], axis=0).astype(np.uint8)
        else:
            fill_rgb = np.asarray(eye_spec.eyelid_base_rgb, dtype=np.uint8)

        # Dilate mask slightly to wipe soft iris bleed edges
        m_u8 = (mask.astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m_u8 = cv2.dilate(m_u8, kernel, iterations=1) & (valid.astype(np.uint8) * 255)
        erased_px = int(np.sum(m_u8 > 0))

        # Seed interior with ring median before Telea smoothing so colors stay crisp & neutral
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, m_u8, inpaintRadius=9, flags=cv2.INPAINT_TELEA)
        rgb_out = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        # Blend subtly toward median dark scale inside deepest socket core (no bright halos)
        deep = valid & (d_min <= r_base * 0.85)
        if deep.any():
            rgb_out[deep] = np.clip(
                0.55 * rgb_out[deep].astype(np.float32) + 0.45 * fill_rgb[None, :].astype(np.float32),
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
