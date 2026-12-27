"""Reusable procedural eye geometry, socket suitability analysis & hand diagnostics.

Pure NumPy + Trimesh + Pillow (zero extra installs). Non-destructively analyzes orbital
pockets and hand digit separation on derived copies — never mutates immutable masters.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import trimesh
from PIL import Image
from pydantic import BaseModel, Field

EyeSpeciesPreset = Literal["human", "reptilian_slit", "creature_amber", "custom"]
SocketSuitability = Literal["suitable_open_socket", "marginal_recessed_pocket", "unsuitable_closed_slit"]


class EyeSocketMetrics(BaseModel):
    side: Literal["left", "right"]
    center_bl: list[float] = Field(min_length=3, max_length=3)
    estimated_radius: float = 0.0
    brow_y_front: float = 0.0
    socket_y_recess: float = 0.0
    cheek_y_front: float = 0.0
    recess_depth: float = 0.0
    aperture_height: float = 0.0
    outward_yaw_deg: float = 0.0
    sample_count: int = 0


class EyeSocketAnalysis(BaseModel):
    glb_path: str
    suitability: SocketSuitability
    left: EyeSocketMetrics | None = None
    right: EyeSocketMetrics | None = None
    recommended_radius: float = 0.0
    rationale: str = ""
    can_insert_cleanly: bool = False


class ProceduralEyeConfig(BaseModel):
    species_preset: EyeSpeciesPreset = "creature_amber"
    left_center_bl: list[float] = Field(min_length=3, max_length=3)
    right_center_bl: list[float] = Field(min_length=3, max_length=3)
    radius: float = Field(default=0.018, gt=0.001, le=0.25)
    left_scale_override: list[float] | None = None
    right_scale_override: list[float] | None = None
    yaw_outward_deg: float = Field(default=12.0, ge=-45.0, le=60.0)
    pitch_deg: float = Field(default=0.0, ge=-30.0, le=30.0)
    iris_rgb: list[int] = Field(default_factory=lambda: [232, 134, 24], min_length=3, max_length=3)
    iris_outer_rgb: list[int] = Field(default_factory=lambda: [168, 62, 12], min_length=3, max_length=3)
    sclera_rgb: list[int] = Field(default_factory=lambda: [222, 214, 202], min_length=3, max_length=3)
    pupil_shape: Literal["round", "vertical_slit"] = "vertical_slit"
    iris_radius_frac: float = Field(default=0.46, ge=0.18, le=0.72)
    pupil_radius_frac: float = Field(default=0.20, ge=0.05, le=0.45)
    cornea_roughness: float = Field(default=0.09, ge=0.02, le=0.35)
    texture_size: int = Field(default=512, ge=128, le=1024)


class HandGeometryDiagnostic(BaseModel):
    glb_path: str
    side: Literal["left", "right"]
    vertex_count: int = 0
    bounds_min_bl: list[float] = Field(default_factory=list)
    bounds_max_bl: list[float] = Field(default_factory=list)
    palm_width: float = 0.0
    hand_length: float = 0.0
    distal_digit_islands: int = 0
    mid_digit_islands: int = 0
    fingers_fused: bool = True
    wrist_center_bl: list[float] = Field(default_factory=list)
    wrist_diameter: float = 0.0
    r4_recommendation: str = ""


def _load_vertices_blender_zup(glb_path: str | Path) -> np.ndarray:
    sc = trimesh.load(str(Path(glb_path).resolve()), force="scene", process=False)
    if not isinstance(sc, trimesh.Scene):
        sc = trimesh.Scene(geometry={"Asset": sc})
    pts = []
    for nd in sc.graph.nodes_geometry:
        xf, gn = sc.graph.get(nd)
        g = sc.geometry[gn]
        if isinstance(g, trimesh.Trimesh) and len(g.vertices):
            pts.append(trimesh.transform_points(np.asarray(g.vertices, dtype=np.float64), xf))
    v = np.concatenate(pts, axis=0)
    # glTF Y-up (x, y, z) -> Blender Z-up (x, -z, y)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1).astype(np.float32)


def analyze_eye_sockets(
    glb_path: str | Path,
    eye_search_box_bl: tuple[list[float], list[float]],
    *,
    species_hint: EyeSpeciesPreset = "human",
) -> EyeSocketAnalysis:
    """Measure left/right orbital pocket depth, brow overhang, and open-aperture suitability.

    Front is canonical Blender ``-Y``; anatomical left is ``+X`` and right is ``-X``.
    """
    vb = _load_vertices_blender_zup(glb_path)
    bmin = np.asarray(eye_search_box_bl[0], dtype=np.float32)
    bmax = np.asarray(eye_search_box_bl[1], dtype=np.float32)
    mask = np.all((vb >= bmin) & (vb <= bmax), axis=1)
    rv = vb[mask]
    if len(rv) < 40:
        return EyeSocketAnalysis(
            glb_path=str(glb_path),
            suitability="unsuitable_closed_slit",
            rationale=f"Insufficient orbital vertices ({len(rv)}) in search box.",
            can_insert_cleanly=False,
        )

    def _measure_side(side: Literal["left", "right"]) -> EyeSocketMetrics | None:
        sm = rv[:, 0] > 0.004 if side == "left" else rv[:, 0] < -0.004
        sv = rv[sm]
        if len(sv) < 20:
            return None
        # Focus on the front half of the eye band (closest to camera at -Y)
        y_cut = float(np.percentile(sv[:, 1], 45))
        fv = sv[sv[:, 1] <= y_cut]
        if len(fv) < 12:
            fv = sv
        z_lo, z_hi = float(np.min(fv[:, 2])), float(np.max(fv[:, 2]))
        z_span = max(1e-4, z_hi - z_lo)
        # Split vertically into cheek (lower 30%), eye band (mid 40%), brow (upper 30%)
        brow = fv[fv[:, 2] >= z_lo + 0.68 * z_span]
        mid = fv[(fv[:, 2] >= z_lo + 0.30 * z_span) & (fv[:, 2] < z_lo + 0.68 * z_span)]
        cheek = fv[fv[:, 2] < z_lo + 0.30 * z_span]
        if len(mid) < 6:
            mid = fv
        brow_y = float(np.percentile(brow[:, 1], 10)) if len(brow) else float(np.min(fv[:, 1]))
        cheek_y = float(np.percentile(cheek[:, 1], 15)) if len(cheek) else float(np.min(fv[:, 1]))
        # Most recessed (largest Y) vertices inside the mid eye band
        socket_y = float(np.percentile(mid[:, 1], 80))
        front_mid_y = float(np.percentile(mid[:, 1], 15))
        recess = max(0.0, socket_y - min(brow_y, cheek_y))
        # Open-aperture estimate: fraction of mid band recessed meaningfully behind brow/cheek
        pocket_pts = mid[mid[:, 1] >= (min(brow_y, cheek_y) + 0.35 * recess)] if recess > 1e-4 else mid
        ap_h = float(np.percentile(pocket_pts[:, 2], 90) - np.percentile(pocket_pts[:, 2], 10)) if len(pocket_pts) >= 4 else 0.0
        cx = float(np.median(pocket_pts[:, 0]))
        cz = float(np.median(pocket_pts[:, 2]))
        cy = float(0.5 * (socket_y + front_mid_y))
        x_span = float(np.percentile(pocket_pts[:, 0], 90) - np.percentile(pocket_pts[:, 0], 10)) if len(pocket_pts) >= 4 else z_span * 0.4
        est_r = max(0.004, min(x_span * 0.48, max(ap_h * 0.58, z_span * 0.16)))
        yaw = 24.0 if species_hint in ("reptilian_slit", "creature_amber") else 10.0
        return EyeSocketMetrics(
            side=side,
            center_bl=[round(cx, 5), round(cy, 5), round(cz, 5)],
            estimated_radius=round(est_r, 5),
            brow_y_front=round(brow_y, 5),
            socket_y_recess=round(socket_y, 5),
            cheek_y_front=round(cheek_y, 5),
            recess_depth=round(recess, 5),
            aperture_height=round(ap_h, 5),
            outward_yaw_deg=yaw,
            sample_count=int(len(mid)),
        )

    left = _measure_side("left")
    right = _measure_side("right")
    if left is None or right is None:
        return EyeSocketAnalysis(
            glb_path=str(glb_path),
            suitability="unsuitable_closed_slit",
            left=left,
            right=right,
            rationale="Could not isolate both bilateral orbital pockets.",
            can_insert_cleanly=False,
        )

    avg_r = 0.5 * (left.estimated_radius + right.estimated_radius)
    avg_recess = 0.5 * (left.recess_depth + right.recess_depth)
    avg_ap = 0.5 * (left.aperture_height + right.aperture_height)
    head_w = float(bmax[0] - bmin[0])
    recess_ratio = avg_recess / max(1e-4, head_w)
    ap_ratio = avg_ap / max(1e-4, avg_r * 2.0)

    if species_hint == "human" and (ap_ratio < 0.72 or avg_ap < 0.011):
        suit: SocketSuitability = "unsuitable_closed_slit"
        can_ins = False
        rat = (
            f"Human orbital aperture too narrow/closed (ap_h={avg_ap*1000:.1f} mm, recess={avg_recess*1000:.1f} mm); "
            "solid AI head mesh has closed sculpted slits without separate eyelid geometry. "
            "Forcing spheres would clip eyelids/brow. Recommend localized socket+eyelid reconstruction in R4."
        )
    elif recess_ratio >= 0.08 and ap_ratio >= 0.75:
        suit = "suitable_open_socket"
        can_ins = True
        rat = (
            f"Open orbital pockets detected (ap_h={avg_ap*1000:.1f} mm, recess={avg_recess*1000:.1f} mm, "
            f"r={avg_r*1000:.1f} mm). Suitable for non-destructive procedural eyeballs."
        )
    else:
        suit = "marginal_recessed_pocket"
        can_ins = avg_recess >= 0.008
        rat = (
            f"Marginal recessed orbital pockets (ap_h={avg_ap*1000:.1f} mm, recess={avg_recess*1000:.1f} mm, "
            f"r={avg_r*1000:.1f} mm). Small cornea-glossy spheres may improve catchlight/readability if carefully inset."
        )

    return EyeSocketAnalysis(
        glb_path=str(glb_path),
        suitability=suit,
        left=left,
        right=right,
        recommended_radius=round(avg_r, 5),
        rationale=rat,
        can_insert_cleanly=can_ins,
    )


def sample_iris_color_from_ref(ref_png_path: str | Path, fallback_rgb: list[int]) -> list[int]:
    """Sample saturated iris color inside the upper-middle face region of a front reference."""
    p = Path(ref_png_path)
    if not p.exists():
        return list(fallback_rgb)
    with Image.open(p) as im:
        rgba = np.asarray(im.convert("RGBA"))
    h, w = rgba.shape[:2]
    # Look inside typical frontal eye band (never hard-fails if blank)
    roi = rgba[int(h * 0.28) : int(h * 0.54), int(w * 0.26) : int(w * 0.74)]
    fg = roi[:, :, 3] > 200
    if not fg.any():
        return list(fallback_rgb)
    rgb = roi[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Bright saturated orange/amber/colored irises stand out clearly from dark scales/skin
    vivid = fg & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 130)
    if int(np.sum(vivid)) < 8:
        return list(fallback_rgb)
    med = np.median(rgb[vivid], axis=0)
    return [int(np.clip(round(c), 0, 255)) for c in med]


def generate_eye_textures(config: ProceduralEyeConfig, out_dir: str | Path) -> dict[str, str]:
    """Generate clean procedural iris/pupil/limbal-ring/sclera base color, ORM, and flat normal PNGs."""
    od = Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    sz = int(config.texture_size)

    # Equirectangular UV: center of iris sits at (u=0.5, v=0.5) facing forward (-Y in Blender / +Z in glTF)
    us = (np.arange(sz, dtype=np.float32) + 0.5) / float(sz)
    vs = (np.arange(sz, dtype=np.float32) + 0.5) / float(sz)
    uu, vv = np.meshgrid(us, vs)
    lon = (uu - 0.5) * 2.0 * math.pi
    lat = (0.5 - vv) * math.pi
    # Angular distance from front pole (lon=0, lat=0)
    ang = np.arccos(np.clip(np.cos(lat) * np.cos(lon), -1.0, 1.0))
    r_norm = ang / (math.pi * 0.5)  # 0 at pupil center, 1 at equator

    # Local 2D coordinates on front iris disk for radial fiber striations & vertical slit pupil
    dx = np.cos(lat) * np.sin(lon)
    dy = np.sin(lat)
    theta = np.arctan2(dy, dx)

    sclera = np.asarray(config.sclera_rgb, dtype=np.float32) / 255.0
    iris_in = np.asarray(config.iris_rgb, dtype=np.float32) / 255.0
    iris_out = np.asarray(config.iris_outer_rgb, dtype=np.float32) / 255.0

    # Start with gently shaded sclera (subtle darkening toward rear)
    scl_shade = np.clip(1.0 - 0.25 * np.clip(r_norm - 0.5, 0.0, 1.5), 0.65, 1.0)
    col = sclera[None, None, :] * scl_shade[:, :, None]

    # Radial iris gradient & organic fibers
    ir_r = float(config.iris_radius_frac)
    t_ir = np.clip(r_norm / max(1e-4, ir_r), 0.0, 1.0)
    fibers = 0.88 + 0.12 * np.sin(theta * 28.0 + 0.7 * np.sin(theta * 9.0)) * np.cos(t_ir * 5.0)
    iris_col = (iris_in[None, None, :] * (1.0 - t_ir[:, :, None] ** 1.3) + iris_out[None, None, :] * (t_ir[:, :, None] ** 1.3)) * fibers[:, :, None]
    # Crisp dark limbal ring framing the outer iris border
    limbal = np.exp(-((r_norm - ir_r) / 0.045) ** 2)
    iris_mask = np.clip((ir_r - r_norm) / 0.025 + 0.5, 0.0, 1.0)
    col = col * (1.0 - iris_mask[:, :, None]) + iris_col * iris_mask[:, :, None]
    col *= (1.0 - 0.65 * limbal[:, :, None])

    # Pupil (round for human, vertical slit for reptilian/drake)
    pu_r = float(config.pupil_radius_frac)
    if config.pupil_shape == "vertical_slit":
        front_hemi = np.cos(lat) * np.cos(lon) > 0.0
        # Narrow horizontal width, tall vertical extent
        slit_d = np.sqrt((dx / max(1e-4, pu_r * 0.36)) ** 2 + (dy / max(1e-4, ir_r * 0.82)) ** 2)
        pupil_mask = np.where(front_hemi, np.clip((1.0 - slit_d) / 0.16 + 0.5, 0.0, 1.0), 0.0)
    else:
        pupil_mask = np.clip((pu_r - r_norm) / 0.025 + 0.5, 0.0, 1.0)
    col = col * (1.0 - pupil_mask[:, :, None]) + np.array([0.02, 0.02, 0.025], dtype=np.float32)[None, None, :] * pupil_mask[:, :, None]

    # Subtle corneal specular glint baked gently so eyes remain readable even in overcast lighting
    if config.species_preset != "human":
        glint_d = np.sqrt((dx - 0.11) ** 2 + (dy - 0.12) ** 2)
        glint = np.exp(-(glint_d / 0.055) ** 2) * 0.35
        col = np.clip(col + glint[:, :, None], 0.0, 1.0)

    bc_u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    # ORM: AO=1.0 (never crushed inside dark eye sockets!), glossy wet cornea, dielectric metallic=0
    orm_u8 = np.empty((sz, sz, 3), dtype=np.uint8)
    orm_u8[:, :, 0] = 255
    orm_u8[:, :, 1] = int(np.clip(round(float(config.cornea_roughness) * 255.0), 8, 255))
    orm_u8[:, :, 2] = 0
    nrm_u8 = np.full((sz, sz, 3), (128, 128, 255), dtype=np.uint8)

    bc_p = od / "eye_base_color.png"
    orm_p = od / "eye_orm.png"
    nrm_p = od / "eye_normal.png"
    Image.fromarray(bc_u8).save(str(bc_p))
    Image.fromarray(orm_u8).save(str(orm_p))
    Image.fromarray(nrm_u8).save(str(nrm_p))
    return {"base_color": str(bc_p), "orm": str(orm_p), "normal_tangent": str(nrm_p)}


def _build_uv_sphere_trimesh(radius: float, segments: int = 24, rings: int = 16) -> trimesh.Trimesh:
    """Create a UV sphere whose (u=0.5, v=0.5) iris center faces glTF +Z (Blender -Y front!)."""
    verts = []
    uvs = []
    faces = []
    for iy in range(rings + 1):
        v = iy / float(rings)
        lat = (0.5 - v) * math.pi  # +pi/2 (top) -> -pi/2 (bottom)
        clat, slat = math.cos(lat), math.sin(lat)
        for ix in range(segments + 1):
            u = ix / float(segments)
            lon = (u - 0.5) * 2.0 * math.pi  # -pi -> +pi, 0 at u=0.5
            # At u=0.5, v=0.5: (x=0, y=0, z=+r) in glTF Y-up (= Blender front -Y!)
            x = radius * clat * math.sin(lon)
            y = radius * slat
            z = radius * clat * math.cos(lon)
            verts.append([x, y, z])
            uvs.append([u, 1.0 - v])
    stride = segments + 1
    for iy in range(rings):
        for ix in range(segments):
            a = iy * stride + ix
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        process=False,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uvs, dtype=np.float32))
    return mesh


def _blender_zup_to_gltf_yup_pt(p: list[float]) -> np.ndarray:
    return np.array([float(p[0]), float(p[2]), -float(p[1])], dtype=np.float64)


def attach_procedural_eyes_to_glb(
    host_uv_glb: str | Path,
    output_glb_path: str | Path,
    config: ProceduralEyeConfig,
    eye_tex_dir: str | Path,
) -> dict[str, Any]:
    """Non-destructively append UV-mapped Eye_Left and Eye_Right nodes into a derived GLB copy."""
    src = Path(host_uv_glb).resolve()
    dst = Path(output_glb_path).resolve()
    if src == dst:
        raise ValueError("output_glb_path must differ from source GLB.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    tex_maps = generate_eye_textures(config, eye_tex_dir)
    scene = trimesh.load(str(src), force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(geometry={"Host": scene})

    for side, ctr_bl, yaw_sign, scale_ov in [
        ("Eye_Left", config.left_center_bl, 1.0, config.left_scale_override),
        ("Eye_Right", config.right_center_bl, -1.0, config.right_scale_override),
    ]:
        mesh = _build_uv_sphere_trimesh(float(config.radius))
        if scale_ov and len(scale_ov) == 3:
            mesh.vertices *= np.asarray(scale_ov, dtype=np.float32)[None, :]
        # Rotate outward around glTF Y-up (Blender +Z) and pitch around X
        yaw = math.radians(float(config.yaw_outward_deg) * yaw_sign)
        pitch = math.radians(float(config.pitch_deg))
        ry = trimesh.transformations.rotation_matrix(yaw, [0.0, 1.0, 0.0])
        rx = trimesh.transformations.rotation_matrix(pitch, [1.0, 0.0, 0.0])
        xf = ry @ rx
        xf[:3, 3] = _blender_zup_to_gltf_yup_pt(ctr_bl)
        scene.geometry[side] = mesh
        scene.graph.update(frame_to=side, frame_from=scene.graph.base_frame, matrix=xf, geometry=side)

    scene.export(str(dst), file_type="glb")
    return {
        "output_glb": str(dst),
        "eye_nodes": ["Eye_Left", "Eye_Right"],
        "textures": tex_maps,
    }


def analyze_hand_geometry(
    glb_path: str | Path,
    hand_box_bl: tuple[list[float], list[float]],
    side: Literal["left", "right"] = "right",
) -> HandGeometryDiagnostic:
    """Lightweight R1 diagnostic quantifying digit separation & wrist socket dimensions for R4."""
    vb = _load_vertices_blender_zup(glb_path)
    bmin = np.asarray(hand_box_bl[0], dtype=np.float32)
    bmax = np.asarray(hand_box_bl[1], dtype=np.float32)
    rv = vb[np.all((vb >= bmin) & (vb <= bmax), axis=1)]
    if len(rv) < 20:
        return HandGeometryDiagnostic(
            glb_path=str(glb_path),
            side=side,
            vertex_count=int(len(rv)),
            r4_recommendation="Insufficient hand vertices in search box.",
        )

    hmin, hmax = rv.min(axis=0), rv.max(axis=0)
    span = hmax - hmin
    # Top 15% (Z) estimates wrist attachment region; bottom slices count separated digit clusters
    wrist_pts = rv[rv[:, 2] >= hmin[2] + 0.85 * span[2]]
    w_ctr = wrist_pts.mean(axis=0) if len(wrist_pts) else rv.mean(axis=0)
    w_diam = float(max(np.ptp(wrist_pts[:, 0]), np.ptp(wrist_pts[:, 1]))) if len(wrist_pts) >= 4 else 0.0

    def _count_slice_islands(z_frac: float) -> int:
        z_t = hmin[2] + z_frac * span[2]
        band = rv[np.abs(rv[:, 2] - z_t) <= max(0.006, span[2] * 0.045)]
        if len(band) < 6:
            return 0
        # Project slice points onto coarse XY plane grid & morph-close so a hollow shell ring counts as 1 lobe
        xy = band[:, :2]
        lo = xy.min(axis=0)
        sz = 48
        ext = max(float(np.max(xy.max(axis=0) - lo)), 1e-4)
        px = np.clip(((xy[:, 0] - lo[0]) / ext * (sz - 9) + 4).astype(np.int32), 0, sz - 1)
        py = np.clip(((xy[:, 1] - lo[1]) / ext * (sz - 9) + 4).astype(np.int32), 0, sz - 1)
        grid = np.zeros((sz, sz), dtype=np.uint8)
        grid[py, px] = 255
        grid = cv2.dilate(grid, np.ones((5, 5), dtype=np.uint8), iterations=1)
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        return sum(1 for ci in range(1, n_cc) if int(stats[ci, cv2.CC_STAT_AREA]) >= 12)

    mid_isl = _count_slice_islands(0.32)
    dist_isl = _count_slice_islands(0.14)
    fused = (mid_isl < 4) and (dist_isl < 4)
    rec = (
        f"Hand exhibits fused/mitten geometry (mid_slice_islands={mid_isl}, distal_islands={dist_isl} vs 5 target digits). "
        "Documented for R4 template-based 5-finger hand replacement using wrist socket below."
        if fused
        else f"Hand shows {max(mid_isl, dist_isl)} separated distal lobes."
    )
    return HandGeometryDiagnostic(
        glb_path=str(glb_path),
        side=side,
        vertex_count=int(len(rv)),
        bounds_min_bl=[round(float(x), 4) for x in hmin],
        bounds_max_bl=[round(float(x), 4) for x in hmax],
        palm_width=round(float(span[0]), 4),
        hand_length=round(float(span[2]), 4),
        distal_digit_islands=int(dist_isl),
        mid_digit_islands=int(mid_isl),
        fingers_fused=bool(fused),
        wrist_center_bl=[round(float(x), 4) for x in w_ctr],
        wrist_diameter=round(w_diam, 4),
        r4_recommendation=rec,
    )
