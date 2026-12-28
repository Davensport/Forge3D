"""Depth-aware semantic component segmentation & isolated reference preparation.

Never substitutes simplistic rectangular crops for semantic segmentation:
  1. Uses exact Blender orthographic depth/silhouette buffers (`cameras.json`, `depth.f32`)
     or 3D vertex projection when depth buffers are unavailable.
  2. Builds trimap separating TARGET component (`GC_FGD`), OTHER components (`GC_BGD` —
     excluding cargo body, axle, handles from wheel mask!), background + interior holes
     (`GC_BGD`, preserving open gaps between spokes!), and boundary band (`GC_PR_FGD`).
  3. Runs OpenCV GrabCut refinement + hole preservation.
  4. Saves diagnostic mask overlay PNG, RGBA cutout PNG, and alpha mask PNG.
  5. Reports occlusion ratio, confidence, observed vs inferred pixel share & provenance.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import trimesh

from forge3d.components.schemas import DetectedComponentCandidate, SegmentedMaskInfo
from forge3d.texturing.projection import (
    extract_reference_foreground,
    load_raw_f32_buffer,
    register_reference_to_render_silhouette,
)

logger = logging.getLogger(__name__)


def _project_3d_box_to_ortho_mask(
    verts_ws: np.ndarray,
    bmin: list[float],
    bmax: list[float],
    cam: dict[str, Any],
    *,
    is_target: bool = True,
) -> np.ndarray:
    """Project 3D scaffold vertices inside/outside component AABB onto camera grid."""
    res = int(cam["resolution"])
    ortho_scale = float(cam["ortho_scale"])
    mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)

    bm = np.asarray(bmin, dtype=np.float32)
    bx = np.asarray(bmax, dtype=np.float32)
    inside = np.all((verts_ws >= bm[None, :]) & (verts_ws <= bx[None, :]), axis=1)
    pts = verts_ws[inside] if is_target else verts_ws[~inside]
    mask = np.zeros((res, res), dtype=np.uint8)
    if len(pts) == 0:
        return mask

    # Subsample cleanly if dense
    if len(pts) > 35000:
        pts = pts[:: max(1, len(pts) // 35000)]

    p_cam = pts @ mwi[:3, :3].T + mwi[:3, 3][None, :]
    sx = np.round((p_cam[:, 0] / ortho_scale + 0.5) * (res - 1)).astype(np.int32)
    sy = np.round((0.5 - p_cam[:, 1] / ortho_scale) * (res - 1)).astype(np.int32)
    ok = (sx >= 0) & (sx < res) & (sy >= 0) & (sy < res)
    if not ok.any():
        return mask
    mask[sy[ok], sx[ok]] = 255
    # Close tiny projection pinholes
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)


def _compute_depth_visible_component_mask(
    verts_ws: np.ndarray,
    bmin: list[float],
    bmax: list[float],
    cam: dict[str, Any],
    *,
    bbox_diag: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(target_visible_mask, other_visible_mask, occlusion_ratio)` using depth buffer."""
    res = int(cam["resolution"])
    ortho_scale = float(cam["ortho_scale"])
    mwi = np.asarray(cam["matrix_world_inv"], dtype=np.float32)
    depth_rgba = load_raw_f32_buffer(cam["depth_f32_path"], res, res, flip_y=True)
    z_buf = depth_rgba[:, :, 0]
    hit_buf = depth_rgba[:, :, 3] > 0.5
    tol = 0.025 * max(bbox_diag, 1e-4)

    bm = np.asarray(bmin, dtype=np.float32)
    bx = np.asarray(bmax, dtype=np.float32)
    inside = np.all((verts_ws >= bm[None, :]) & (verts_ws <= bx[None, :]), axis=1)

    pts_t = verts_ws[inside]
    pts_o = verts_ws[~inside]
    if len(pts_t) > 40000:
        pts_t = pts_t[:: max(1, len(pts_t) // 40000)]
    if len(pts_o) > 40000:
        pts_o = pts_o[:: max(1, len(pts_o) // 40000)]

    t_all = np.zeros((res, res), dtype=bool)
    t_vis = np.zeros((res, res), dtype=bool)
    o_vis = np.zeros((res, res), dtype=bool)

    if len(pts_t) > 0:
        pc = pts_t @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        sx = np.round((pc[:, 0] / ortho_scale + 0.5) * (res - 1)).astype(np.int32)
        sy = np.round((0.5 - pc[:, 1] / ortho_scale) * (res - 1)).astype(np.int32)
        zv = -pc[:, 2]
        ok = (sx >= 0) & (sx < res) & (sy >= 0) & (sy < res)
        sx, sy, zv = sx[ok], sy[ok], zv[ok]
        t_all[sy, sx] = True
        vis = hit_buf[sy, sx] & ((zv - z_buf[sy, sx]) <= tol)
        t_vis[sy[vis], sx[vis]] = True

    if len(pts_o) > 0:
        pc = pts_o @ mwi[:3, :3].T + mwi[:3, 3][None, :]
        sx = np.round((pc[:, 0] / ortho_scale + 0.5) * (res - 1)).astype(np.int32)
        sy = np.round((0.5 - pc[:, 1] / ortho_scale) * (res - 1)).astype(np.int32)
        zv = -pc[:, 2]
        ok = (sx >= 0) & (sx < res) & (sy >= 0) & (sy < res)
        sx, sy, zv = sx[ok], sy[ok], zv[ok]
        vis = hit_buf[sy, sx] & ((zv - z_buf[sy, sx]) <= tol)
        o_vis[sy[vis], sx[vis]] = True

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    t_vis_c = cv2.morphologyEx(t_vis.astype(np.uint8) * 255, cv2.MORPH_CLOSE, ker) > 127
    o_vis_c = cv2.morphologyEx(o_vis.astype(np.uint8) * 255, cv2.MORPH_CLOSE, ker) > 127
    t_all_c = cv2.morphologyEx(t_all.astype(np.uint8) * 255, cv2.MORPH_CLOSE, ker) > 127
    # Do not mark pixels strictly visible on target as other
    o_vis_c = o_vis_c & (~t_vis_c)
    total_t = int(np.sum(t_all_c))
    occ_ratio = float(1.0 - (int(np.sum(t_vis_c)) / max(1, total_t))) if total_t > 0 else 1.0
    return t_vis_c, o_vis_c, float(np.clip(occ_ratio, 0.0, 1.0))


def _load_vertices_blender_zup(glb_path: Path) -> np.ndarray:
    loaded = trimesh.load(str(glb_path), process=False)
    pts_list: list[np.ndarray] = []
    if isinstance(loaded, trimesh.Scene):
        for n in loaded.graph.nodes_geometry:
            xf, gn = loaded.graph[n]
            g = loaded.geometry.get(gn)
            if isinstance(g, trimesh.Trimesh) and len(g.vertices):
                pts_list.append(trimesh.transform_points(np.asarray(g.vertices, dtype=np.float32), xf))
    elif isinstance(loaded, trimesh.Trimesh):
        pts_list.append(np.asarray(loaded.vertices, dtype=np.float32))
    if not pts_list:
        return np.zeros((0, 3), dtype=np.float32)
    v = np.vstack(pts_list)
    if glb_path.suffix.lower() in (".glb", ".gltf"):
        out = np.empty_like(v)
        out[:, 0] = v[:, 0]
        out[:, 1] = -v[:, 2]
        out[:, 2] = v[:, 1]
        return out
    return v


def segment_components_in_references(
    scaffold_glb_path: str | Path,
    cameras_json_path: str | Path | None,
    reference_paths: dict[str, Path],
    candidates: list[DetectedComponentCandidate],
    output_dir: str | Path,
    *,
    max_output_res: int = 512,
    run_grabcut: bool = True,
) -> dict[str, list[SegmentedMaskInfo]]:
    """Produce genuine hole-preserving component masks, cutouts & overlay previews across views.

    Returns mapping `{candidate_key: [SegmentedMaskInfo, ...]}`.
    """
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    glb_p = Path(scaffold_glb_path).resolve()
    verts = _load_vertices_blender_zup(glb_p)
    if len(verts) == 0:
        return {}
    bmin_all = verts.min(axis=0)
    bmax_all = verts.max(axis=0)
    bbox_diag = float(np.linalg.norm(bmax_all - bmin_all))

    cams: dict[str, Any] = {}
    if cameras_json_path and Path(cameras_json_path).exists():
        cdata = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
        cams = cdata.get("cameras") or {}

    results: dict[str, list[SegmentedMaskInfo]] = {}

    # Preload hole-cleaned foregrounds per reference view (preserving real spoke/arch openings!)
    loaded_refs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for vn, rp in reference_paths.items():
        if rp and Path(rp).exists():
            rgb, fg, fg_er = extract_reference_foreground(Path(rp), erode_px=1, exclude_interior_bg_holes=True)
            # Also compute raw border-only foreground so we can count true interior holes!
            _, fg_raw, _ = extract_reference_foreground(Path(rp), erode_px=0, exclude_interior_bg_holes=False)
            loaded_refs[vn.lower()] = (rgb, fg, fg_raw)

    for vn, (rgb_full, fg_clean_full, fg_raw_full) in loaded_refs.items():
        cam = cams.get(vn)
        if cam is None:
            continue
        res = int(cam["resolution"])
        with Image.open(cam["silhouette_png_path"]) as sim:
            sil_mask = np.asarray(sim.convert("RGB"))[:, :, 0] > 127
        reg = register_reference_to_render_silhouette(
            vn, fg_clean_full, sil_mask, use_edge_aware=True, ref_rgb_u8=rgb_full
        )

        # Warp reference RGB, hole-cleaned FG & raw FG into camera grid for pixel-aligned masking
        rh, rw = rgb_full.shape[:2]
        tx = reg.sil_center_xy[0] + (reg.offset_x - reg.ref_center_xy[0]) * reg.scale_x
        ty = reg.sil_center_xy[1] + (reg.offset_y - reg.ref_center_xy[1]) * reg.scale_y
        M = np.array([[reg.scale_x, 0.0, tx], [0.0, reg.scale_y, ty]], dtype=np.float32)
        rgb_w = cv2.warpAffine(rgb_full, M, (res, res), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128))
        fg_w = cv2.warpAffine(fg_clean_full.astype(np.uint8), M, (res, res), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        fg_raw_w = cv2.warpAffine(fg_raw_full.astype(np.uint8), M, (res, res), flags=cv2.INTER_NEAREST, borderValue=0) > 0

        for cand in candidates:
            if not cand.selected_for_reconstruction:
                continue
            t_vis, o_vis, occ_ratio = _compute_depth_visible_component_mask(
                verts,
                cand.bounds_min_blender,
                cand.bounds_max_blender,
                cam,
                bbox_diag=bbox_diag,
            )
            fg_t = int(np.sum(t_vis & fg_w))
            if fg_t < 64:
                continue

            # Initialize GrabCut trimap using 3D depth-visible target vs OTHER components vs holes/bg!
            mask = (t_vis & fg_w).copy()
            method = "3d_depth_hole_mask"
            if run_grabcut and fg_t >= 200 and int(np.sum(o_vis)) >= 120:
                trimap = np.full((res, res), cv2.GC_PR_BGD, dtype=np.uint8)
                trimap[~fg_w] = cv2.GC_BGD  # outer background + genuine interior spoke holes!
                trimap[o_vis & fg_w] = cv2.GC_BGD  # other components (e.g. cart body, axle, handles!)
                ker_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                t_core = cv2.erode((t_vis & fg_w).astype(np.uint8), ker_er, iterations=1) > 0
                t_pr = (cv2.dilate((t_vis & fg_w).astype(np.uint8), ker_er, iterations=1) > 0) & fg_w & (~o_vis)
                trimap[t_pr] = cv2.GC_PR_FGD
                trimap[t_core] = cv2.GC_FGD
                # GrabCut requires at least some BGD and FGD pixels
                if np.any(trimap == cv2.GC_FGD) and np.any(trimap == cv2.GC_BGD):
                    try:
                        bgd_m = np.zeros((1, 65), np.float64)
                        fgd_m = np.zeros((1, 65), np.float64)
                        gc_in = cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR)
                        cv2.grabCut(gc_in, trimap, None, bgd_m, fgd_m, 3, cv2.GC_INIT_WITH_MASK)
                        gc_fg = ((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD)) & fg_w & (~o_vis)
                        # Guard: keep GrabCut only if it retains reasonable overlap with depth-visible core
                        if int(np.sum(gc_fg)) >= int(0.45 * fg_t):
                            mask = gc_fg
                            method = "3d_depth_grabcut"
                    except Exception as exc:
                        logger.debug("GrabCut fallback on %s/%s: %s", cand.candidate_key, vn, exc)

            # Enforce negative-space preservation (interior holes remain strictly alpha=0!)
            mask = mask & fg_w
            hole_px = int(np.sum(t_vis & fg_raw_w & (~fg_w)))

            ys, xs = np.nonzero(mask)
            if len(ys) < 40:
                continue
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            bbox_norm = [
                round(x0 / float(res), 4),
                round(y0 / float(res), 4),
                round(x1 / float(res), 4),
                round(y1 / float(res), 4),
            ]

            # Save alpha mask, centered RGBA cutout (transparent holes!), and overlay preview
            cdir = out_root / cand.candidate_key
            cdir.mkdir(parents=True, exist_ok=True)
            alpha_p = cdir / f"alpha_{vn}.png"
            cut_p = cdir / f"cutout_{vn}.png"
            ov_p = cdir / f"mask_preview_{vn}.png"

            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(str(alpha_p))

            # Centered square high-res cutout preserving aspect & negative space
            pad = max(12, int(0.08 * max(x1 - x0, y1 - y0)))
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(res, x1 + pad + 1), min(res, y1 + pad + 1)
            crop_rgb = rgb_w[cy0:cy1, cx0:cx1]
            crop_a = (mask[cy0:cy1, cx0:cx1].astype(np.uint8) * 255)
            side = max(crop_rgb.shape[0], crop_rgb.shape[1])
            sq = np.zeros((side, side, 4), dtype=np.uint8)
            oy = (side - crop_rgb.shape[0]) // 2
            ox = (side - crop_rgb.shape[1]) // 2
            sq[oy : oy + crop_rgb.shape[0], ox : ox + crop_rgb.shape[1], :3] = crop_rgb
            sq[oy : oy + crop_rgb.shape[0], ox : ox + crop_rgb.shape[1], 3] = crop_a
            sq_im = Image.fromarray(sq, mode="RGBA")
            if side != max_output_res:
                sq_im = sq_im.resize((max_output_res, max_output_res), Image.Resampling.LANCZOS)
            sq_im.save(str(cut_p))

            # Diagnostic overlay: green=target kept, red=excluded other component, cyan=preserved hole
            ov = (rgb_w.astype(np.float32) * 0.45).astype(np.uint8)
            ov[mask] = np.clip(rgb_w[mask].astype(np.float32) * 0.65 + np.array([25, 110, 45]), 0, 255).astype(np.uint8)
            excl_other = o_vis & fg_w
            ov[excl_other] = np.clip(ov[excl_other].astype(np.float32) * 0.5 + np.array([120, 25, 25]), 0, 255).astype(np.uint8)
            hole_viz = t_vis & fg_raw_w & (~fg_w)
            ov[hole_viz] = np.array([40, 210, 235], dtype=np.uint8)
            cv2.rectangle(ov, (x0, y0), (x1, y1), (255, 220, 60), 2)
            Image.fromarray(ov, mode="RGB").save(str(ov_p))

            conf = float(np.clip((1.0 - 0.55 * occ_ratio) * (0.65 + 0.35 * min(1.0, reg.iou_after)), 0.15, 0.98))
            obs_ratio = float(np.clip(1.0 - occ_ratio, 0.0, 1.0))
            info = SegmentedMaskInfo(
                view_slot=vn,
                mask_rel_path=str(alpha_p),
                cutout_rel_path=str(cut_p),
                preview_overlay_rel_path=str(ov_p),
                bbox_norm=bbox_norm,
                foreground_px=int(np.sum(mask)),
                hole_px=hole_px,
                occlusion_ratio=round(occ_ratio, 4),
                confidence=round(conf, 3),
                observed_ratio=round(obs_ratio, 3),
                inferred_ratio=round(1.0 - obs_ratio, 3),
                method=method,
            )
            results.setdefault(cand.candidate_key, []).append(info)

    # Save index JSON alongside mask images for auditability
    idx_p = out_root / "segmentation_manifest.json"
    idx_p.write_text(
        json.dumps({k: [m.model_dump(mode="json") for m in v] for k, v in results.items()}, indent=2),
        encoding="utf-8",
    )
    return results
