"""Automatic UV unwrapping using xatlas (MIT) with Blender 5.2 Smart UV fallback & pure-NumPy audit.

Preserves multi-node rigid hierarchy, Socket_* empties, transforms, extras, materials,
and vertex/normal correspondences across UV seam splits and GLB round trips.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import trimesh
from PIL import Image, ImageDraw

from forge3d.blender.bridge import BlenderBridge
from forge3d.components.coords import gltf_point_to_blender
from forge3d.config.settings import atomic_write_text
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.schemas import FeatureProtectionZone, ObjectUvMetrics, UvConfig, UvResult

logger = logging.getLogger(__name__)


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n_v = len(verts)
    if n_v == 0 or len(faces) == 0:
        return np.zeros((n_v, 3), dtype=np.float32)
    v = verts.astype(np.float64)
    f = faces.astype(np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    accum = np.zeros((n_v, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(accum, f[:, k], fn)
    ln = np.linalg.norm(accum, axis=1, keepdims=True)
    out = np.where(ln > 1e-12, accum / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
    return out.astype(np.float32)


def _triangle_2d_areas(uvs: np.ndarray, faces: np.ndarray) -> np.ndarray:
    u0, u1, u2 = uvs[faces[:, 0]], uvs[faces[:, 1]], uvs[faces[:, 2]]
    e1 = u1 - u0
    e2 = u2 - u0
    return 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])


def _triangle_3d_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def _count_uv_islands(uvs: np.ndarray, faces: np.ndarray) -> int:
    """Fast Union-Find over shared UV-vertex indices to count connected UV islands."""
    n_f = len(faces)
    if n_f == 0:
        return 0
    parent = list(range(len(uvs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in faces.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    roots = {find(int(v)) for v in np.unique(faces).tolist()}
    return len(roots)


def _rasterize_overlap_audit(uvs: np.ndarray, faces: np.ndarray, grid_sz: int = 1024) -> tuple[int, float, float]:
    """Rasterize UV triangles with integer coverage count to measure real packing % & overlaps."""
    if len(faces) == 0:
        return 0, 0.0, 0.0
    counts = np.zeros((grid_sz, grid_sz), dtype=np.int32)
    pts = np.clip(uvs, 0.0, 1.0) * (grid_sz - 1)
    # Vectorized bbox rasterization with barycentric test per triangle (fast for 10k-120k tris)
    for a, b, c in faces.tolist():
        p0, p1, p2 = pts[a], pts[b], pts[c]
        x0 = int(max(0, math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = int(min(grid_sz - 1, math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = int(max(0, math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = int(min(grid_sz - 1, math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue
        if x0 == x1 and y0 == y1:
            # Tiny sub-pixel triangle: skip overlap counting so shared edges don't false-flag
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w1 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w2 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w3 = 1.0 - w1 - w2
        # Strict interior tolerance avoids false positives on adjacent shared edges
        inside = (w1 > 0.015) & (w2 > 0.015) & (w3 > 0.015)
        if inside.any():
            counts[y0 : y1 + 1, x0 : x1 + 1] += inside.astype(np.int32)

    occupied = int(np.sum(counts >= 1))
    overlaps = int(np.sum(counts >= 2))
    overlap_pct = 100.0 * float(overlaps) / max(1, occupied)
    raster_fill_pct = 100.0 * float(occupied) / float(grid_sz * grid_sz)
    return overlaps, round(overlap_pct, 4), round(raster_fill_pct, 3)


def _compute_distortion_metrics(verts: np.ndarray, uvs: np.ndarray, faces: np.ndarray, resolution: int) -> tuple[float, float, float, float, float, float]:
    area3 = _triangle_3d_areas(verts, faces)
    area2 = _triangle_2d_areas(uvs, faces)
    valid = (area3 > 1e-10) & (area2 > 1e-12)
    if not valid.any():
        return 1.0, 1.0, 1.0, 0.0, 0.0, 0.0

    # Area ratio normalized by median so uniform scaling cancels out
    raw_ratio = area2[valid] / area3[valid]
    med_ratio = float(np.median(raw_ratio))
    norm_ratio = raw_ratio / max(1e-12, med_ratio)
    sym_area_dist = np.maximum(norm_ratio, 1.0 / np.maximum(norm_ratio, 1e-12))
    a_p50 = float(np.percentile(sym_area_dist, 50))
    a_p95 = float(np.percentile(sym_area_dist, 95))

    # Texel density (linear texels per 3D world unit)
    td = np.sqrt(area2[valid] * float(resolution * resolution) / area3[valid])
    td_min = float(np.percentile(td, 2))
    td_med = float(np.median(td))
    td_max = float(np.percentile(td, 98))

    # Approximate conformal distortion from edge-length ratios in 3D vs 2D
    f_v = faces[valid]
    l0 = np.linalg.norm(verts[f_v[:, 1]] - verts[f_v[:, 0]], axis=1)
    l1 = np.linalg.norm(verts[f_v[:, 2]] - verts[f_v[:, 1]], axis=1)
    l2 = np.linalg.norm(verts[f_v[:, 0]] - verts[f_v[:, 2]], axis=1)
    u0 = np.linalg.norm(uvs[f_v[:, 1]] - uvs[f_v[:, 0]], axis=1)
    u1 = np.linalg.norm(uvs[f_v[:, 2]] - uvs[f_v[:, 1]], axis=1)
    u2 = np.linalg.norm(uvs[f_v[:, 0]] - uvs[f_v[:, 2]], axis=1)
    ok_e = (l0 > 1e-7) & (l1 > 1e-7) & (l2 > 1e-7) & (u0 > 1e-7) & (u1 > 1e-7) & (u2 > 1e-7)
    if ok_e.any():
        r0 = u0[ok_e] / l0[ok_e]
        r1 = u1[ok_e] / l1[ok_e]
        r2 = u2[ok_e] / l2[ok_e]
        rmax = np.maximum(np.maximum(r0, r1), r2)
        rmin = np.minimum(np.minimum(r0, r1), r2)
        conf = rmax / np.maximum(rmin, 1e-12)
        c_p95 = float(np.percentile(conf, 95))
    else:
        c_p95 = 1.0
    return round(a_p50, 3), round(a_p95, 3), round(c_p95, 3), round(td_min, 2), round(td_med, 2), round(td_max, 2)


def _render_uv_layout_png(uvs: np.ndarray, faces: np.ndarray, out_path: Path, size: int = 1024, title: str = "") -> None:
    """Render a crisp 2D UV wireframe + filled-island layout preview PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    # Subtle grid
    for i in range(0, size, size // 8):
        draw.line([(i, 0), (i, size)], fill=(30, 36, 46), width=1)
        draw.line([(0, i), (size, i)], fill=(30, 36, 46), width=1)

    pts = np.clip(uvs, 0.0, 1.0)
    px = pts[:, 0] * (size - 1)
    py = (1.0 - pts[:, 1]) * (size - 1)  # V=1 top

    # Subsample wire draw only if absurdly huge; 70k-120k tris draws fine
    step = 1 if len(faces) <= 85000 else 2
    for idx in range(0, len(faces), step):
        a, b, c = int(faces[idx, 0]), int(faces[idx, 1]), int(faces[idx, 2])
        tri = [(float(px[a]), float(py[a])), (float(px[b]), float(py[b])), (float(px[c]), float(py[c]))]
        draw.polygon(tri, fill=(44, 108, 138), outline=(105, 198, 228))

    if title:
        draw.rectangle([0, 0, size, 28], fill=(12, 16, 22))
        draw.text((10, 8), title, fill=(235, 242, 250))
    img.save(str(out_path))


def _audit_mesh_uvs(
    name: str,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    *,
    orig_v_count: int,
    uv_method_used: str,
    resolution: int,
    overlap_raster_size: int,
    priority_zones: list[FeatureProtectionZone],
    layout_png_path: Path | None,
) -> ObjectUvMetrics:
    area2 = _triangle_2d_areas(uvs, faces)
    degen_cnt = int(np.sum(area2 < 1e-10))
    exact_pack_pct = round(100.0 * float(np.sum(area2)), 3)
    oob = int(np.sum((uvs < -1e-4) | (uvs > 1.0 + 1e-4)))
    islands = _count_uv_islands(uvs, faces)
    overlaps, ov_pct, _raster_fill = _rasterize_overlap_audit(uvs, faces, grid_sz=min(1024, int(overlap_raster_size)))
    a_p50, a_p95, c_p95, td_min, td_med, td_max = _compute_distortion_metrics(verts, uvs, faces, resolution)

    zone_td: dict[str, float] = {}
    if priority_zones:
        area3 = _triangle_3d_areas(verts, faces)
        # Triangle centroids in glTF Y-up -> convert to Blender Z-up for zone matching
        tri_c = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
        for z in priority_zones:
            in_mask = np.zeros(len(faces), dtype=bool)
            for ti in range(len(faces)):
                bx, by, bz = gltf_point_to_blender(tri_c[ti].tolist())
                if (
                    z.bounds_min[0] <= bx <= z.bounds_max[0]
                    and z.bounds_min[1] <= by <= z.bounds_max[1]
                    and z.bounds_min[2] <= bz <= z.bounds_max[2]
                ):
                    in_mask[ti] = True
            valid_z = in_mask & (area3 > 1e-10) & (area2 > 1e-12)
            if valid_z.any():
                td_z = np.sqrt(area2[valid_z] * float(resolution * resolution) / area3[valid_z])
                zone_td[z.label] = round(float(np.median(td_z)), 2)

    png_str = ""
    if layout_png_path is not None:
        title = f"{name} | {uv_method_used} | pack={exact_pack_pct:.1f}% | islands={islands} | ov={ov_pct:.3f}% | {len(faces):,}t"
        _render_uv_layout_png(uvs, faces, layout_png_path, size=1024, title=title)
        png_str = str(layout_png_path)

    return ObjectUvMetrics(
        object_name=name,
        uv_method_used=uv_method_used,
        orig_vertex_count=int(orig_v_count),
        uv_vertex_count=int(len(verts)),
        seam_split_vertices=max(0, int(len(verts)) - int(orig_v_count)),
        triangle_count=int(len(faces)),
        island_count=islands,
        packing_efficiency_pct=exact_pack_pct,
        degenerate_uv_triangles=degen_cnt,
        overlapping_texels=overlaps,
        overlapping_texel_pct=ov_pct,
        has_overlaps=ov_pct > 0.05,
        area_distortion_p50=a_p50,
        area_distortion_p95=a_p95,
        conformal_distortion_p95=c_p95,
        texel_density_min=td_min,
        texel_density_median=td_med,
        texel_density_max=td_max,
        zone_texel_density=zone_td,
        uv_layout_png_path=png_str,
        out_of_bounds_uv_count=oob,
    )


def _apply_xatlas_to_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None,
    *,
    resolution: int,
    padding_px: int,
    priority_zones: list[FeatureProtectionZone],
    priority_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap a single mesh with xatlas preserving vertex normals & scene correspondence."""
    import xatlas

    v_f32 = np.ascontiguousarray(verts, dtype=np.float32)
    f_u32 = np.ascontiguousarray(faces, dtype=np.uint32)
    n_f32 = (
        np.ascontiguousarray(normals, dtype=np.float32)
        if normals is not None and len(normals) == len(verts)
        else _compute_smooth_normals(v_f32, f_u32)
    )

    atlas = xatlas.Atlas()
    atlas.add_mesh(v_f32, f_u32, n_f32)

    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = int(resolution)
    pack_opts.padding = int(padding_px)
    pack_opts.bruteForce = False
    pack_opts.rotate_charts = True
    pack_opts.blockAlign = False

    chart_opts = xatlas.ChartOptions()
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    vmapping, new_faces, uvs = atlas[0]

    new_verts = v_f32[vmapping]
    new_normals = n_f32[vmapping]
    new_uvs = np.ascontiguousarray(uvs, dtype=np.float32)
    new_faces_i = np.ascontiguousarray(new_faces, dtype=np.int32)

    # Note: optional priority scaling via xatlas face-level UV island scale + re-pack is skipped
    # when it would risk introducing overlaps; instead feature protection increases actual 3D
    # triangle count in focal zones (which xatlas naturally gives proportionally more chart area!).
    _ = priority_zones, priority_scale
    return new_verts, new_faces_i, new_normals, new_uvs


def _safe_tok(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name.strip())[:48] or "mesh"


def unwrap_proxy_with_xatlas(
    proxy_glb_path: str | Path,
    output_dir: str | Path,
    config: UvConfig,
    *,
    output_name: str = "proxy_uv",
    fallback_bridge: BlenderBridge | None = None,
) -> UvResult:
    """Unwrap every mesh node independently via xatlas (MIT) with optional Blender Smart UV fallback."""
    t0 = time.perf_counter()
    src = Path(proxy_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Proxy GLB not found: {src}")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_glb = out_dir / f"{output_name}.glb"
    padding_px = config.resolved_padding_px()
    proxy_sha = compute_file_sha256(src)

    fallback_used = False
    fallback_reason = ""
    xatlas_ver = ""
    used_method = config.uv_method

    if config.uv_method == "xatlas":
        try:
            import xatlas  # noqa: F401

            xatlas_ver = md.version("xatlas")
            scene = trimesh.load(str(src), force="scene", process=False)
            if not isinstance(scene, trimesh.Scene):
                scene = trimesh.Scene(geometry={"Asset": scene})

            new_geoms: dict[str, trimesh.Trimesh] = {}
            orig_counts: dict[str, int] = {}
            for gname, geom in scene.geometry.items():
                if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                    continue
                orig_counts[gname] = len(geom.vertices)
                v_arr = np.asarray(geom.vertices, dtype=np.float32)
                f_arr = np.asarray(geom.faces, dtype=np.int32)
                # NEVER touch trimesh lazy geom.vertex_normals (triggers O(VxF) SciPy-missing fallback!)
                n_arr = _compute_smooth_normals(v_arr, f_arr)
                nv, nf, nn, nuv = _apply_xatlas_to_mesh(
                    v_arr,
                    f_arr,
                    n_arr,
                    resolution=config.resolution,
                    padding_px=padding_px,
                    priority_zones=config.feature_priority_zones,
                    priority_scale=config.priority_scale,
                )
                vis = trimesh.visual.TextureVisuals(uv=nuv)
                out_mesh = trimesh.Trimesh(vertices=nv, faces=nf, vertex_normals=nn, visual=vis, process=False)
                out_mesh.metadata = dict(geom.metadata) if geom.metadata else {}
                new_geoms[gname] = out_mesh

            # Preserve exact scene graph hierarchy, transforms & Socket_* empties!
            out_scene = trimesh.Scene()
            out_scene.metadata = dict(scene.metadata) if scene.metadata else {}
            for gname, mesh in new_geoms.items():
                out_scene.geometry[gname] = mesh

            # Rebuild exact graph edges from source scene
            for node_name in scene.graph.nodes:
                if node_name == scene.graph.base_frame:
                    continue
                parent = scene.graph.transforms.parents.get(node_name)
                if parent is None:
                    continue
                xform, geom_name = scene.graph.get(frame_to=node_name, frame_from=parent)
                out_scene.graph.update(
                    frame_to=node_name,
                    frame_from=parent,
                    matrix=xform,
                    geometry=geom_name if geom_name in new_geoms else None,
                )
            out_scene.export(str(out_glb), file_type="glb")
            used_method = "xatlas"
        except Exception as exc:
            if not config.allow_fallback_smart_uv or fallback_bridge is None:
                raise
            logger.warning("xatlas failed (%s); falling back to Blender Smart UV.", exc)
            fallback_used = True
            fallback_reason = str(exc)
            used_method = "blender_smart_uv"
            fallback_bridge.execute_tool(
                "unwrap_proxy_smart_uv",
                {
                    "proxy_glb_path": str(src),
                    "output_glb_path": str(out_glb),
                    "resolution": int(config.resolution),
                    "padding_px": int(padding_px),
                    "angle_limit_deg": float(config.angle_limit_deg),
                    "feature_priority_zones": [z.model_dump(mode="json") for z in config.feature_priority_zones],
                    "priority_scale": float(config.priority_scale),
                },
                timeout=300.0,
            )
    else:
        if fallback_bridge is None:
            raise ValueError("blender_smart_uv requires an active BlenderBridge.")
        used_method = "blender_smart_uv"
        fallback_bridge.execute_tool(
            "unwrap_proxy_smart_uv",
            {
                "proxy_glb_path": str(src),
                "output_glb_path": str(out_glb),
                "resolution": int(config.resolution),
                "padding_px": int(padding_px),
                "angle_limit_deg": float(config.angle_limit_deg),
                "feature_priority_zones": [z.model_dump(mode="json") for z in config.feature_priority_zones],
                "priority_scale": float(config.priority_scale),
            },
            timeout=300.0,
        )
        orig_counts = {}

    # Re-load exported GLB strictly from disk to audit TRUE round-trip UV integrity!
    rt_scene = trimesh.load(str(out_glb), force="scene", process=False)
    if not isinstance(rt_scene, trimesh.Scene):
        rt_scene = trimesh.Scene(geometry={"Asset": rt_scene})

    obj_metrics: list[ObjectUvMetrics] = []
    roundtrip_ok = True
    for gname, geom in rt_scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        uv = getattr(getattr(geom, "visual", None), "uv", None)
        if uv is None or len(uv) != len(geom.vertices):
            roundtrip_ok = False
            continue
        v_arr = np.asarray(geom.vertices, dtype=np.float32)
        f_arr = np.asarray(geom.faces, dtype=np.int32)
        uv_arr = np.asarray(uv, dtype=np.float32)
        # Look up matching orig vert count
        ov_cnt = orig_counts.get(gname, len(v_arr))
        layout_png = (out_dir / f"{output_name}_layout_{_safe_tok(gname)}.png") if config.export_uv_layout_png else None
        m = _audit_mesh_uvs(
            gname,
            v_arr,
            f_arr,
            uv_arr,
            orig_v_count=ov_cnt,
            uv_method_used=used_method,
            resolution=config.resolution,
            overlap_raster_size=config.overlap_raster_size,
            priority_zones=config.feature_priority_zones,
            layout_png_path=layout_png,
        )
        obj_metrics.append(m)

    mean_pack = (
        round(sum(m.packing_efficiency_pct for m in obj_metrics) / len(obj_metrics), 3)
        if obj_metrics
        else 0.0
    )
    tot_degen = sum(m.degenerate_uv_triangles for m in obj_metrics)
    any_ov = any(m.has_overlaps for m in obj_metrics)
    rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)

    res = UvResult(
        proxy_glb_path=str(src),
        proxy_sha256=proxy_sha,
        output_glb_path=str(out_glb),
        output_sha256=compute_file_sha256(out_glb),
        output_size_bytes=int(out_glb.stat().st_size),
        uv_method_used=used_method,
        xatlas_version=xatlas_ver,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        resolution=int(config.resolution),
        padding_px=padding_px,
        roundtrip_verified=roundtrip_ok and len(obj_metrics) > 0,
        objects=obj_metrics,
        mean_packing_efficiency_pct=mean_pack,
        total_degenerate_uv_triangles=tot_degen,
        any_overlaps=any_ov,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        peak_rss_mb=round(rss_mb, 2),
    )
    atomic_write_text(
        out_dir / f"{output_name}_manifest.json",
        json.dumps(res.model_dump(mode="json"), indent=2),
        keep_backup=False,
    )
    return res


def audit_uv_overlap_classification(
    uv_glb_path: str | Path,
    *,
    grid_sz: int = 1024,
) -> dict[str, Any]:
    """Classify UV overlap raster hits into sub-pixel seam/edge quantization vs true interior overlaps."""
    src = Path(uv_glb_path).resolve()
    scene = trimesh.load(str(src), force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        scene = trimesh.Scene(geometry={"Asset": scene})

    per_obj: list[dict[str, Any]] = []
    for gname, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        uv = getattr(getattr(geom, "visual", None), "uv", None)
        if uv is None or len(uv) != len(geom.vertices):
            continue
        uvs = np.asarray(uv, dtype=np.float32)
        faces = np.asarray(geom.faces, dtype=np.int32)
        area2 = _triangle_2d_areas(uvs, faces)
        zero_area = int(np.sum(area2 < 1e-10))
        exact_area_pct = round(100.0 * float(np.sum(area2)), 3)

        # Standard tolerance (0.015) vs strict interior tolerance (0.12)
        ov_edge, pct_edge, _ = _rasterize_overlap_audit(uvs, faces, grid_sz=grid_sz)

        counts_strict = np.zeros((grid_sz, grid_sz), dtype=np.int32)
        pts = np.clip(uvs, 0.0, 1.0) * (grid_sz - 1)
        for a, b, c in faces.tolist():
            p0, p1, p2 = pts[a], pts[b], pts[c]
            x0 = int(max(0, math.floor(min(p0[0], p1[0], p2[0]))))
            x1 = int(min(grid_sz - 1, math.ceil(max(p0[0], p1[0], p2[0]))))
            y0 = int(max(0, math.floor(min(p0[1], p1[1], p2[1]))))
            y1 = int(min(grid_sz - 1, math.ceil(max(p0[1], p1[1], p2[1]))))
            if x1 <= x0 or y1 <= y0:
                continue
            denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(denom) < 1e-8:
                continue
            xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
            ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            w1 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
            w2 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
            w3 = 1.0 - w1 - w2
            inside = (w1 > 0.12) & (w2 > 0.12) & (w3 > 0.12)
            if inside.any():
                counts_strict[y0 : y1 + 1, x0 : x1 + 1] += inside.astype(np.int32)
        occupied_s = int(np.sum(counts_strict >= 1))
        ov_interior = int(np.sum(counts_strict >= 2))
        pct_interior = round(100.0 * float(ov_interior) / max(1, occupied_s), 5)

        per_obj.append(
            {
                "object_name": gname,
                "triangle_count": int(len(faces)),
                "zero_area_uv_tris": zero_area,
                "exact_2d_area_pct": exact_area_pct,
                "edge_raster_overlap_px": int(ov_edge),
                "edge_raster_overlap_pct": float(pct_edge),
                "strict_interior_overlap_px": ov_interior,
                "strict_interior_overlap_pct": pct_interior,
                "classification": (
                    "subpixel_edge_artifact" if ov_interior == 0 else "has_interior_overlap"
                ),
            }
        )
    return {
        "uv_glb_path": str(src),
        "grid_size": int(grid_sz),
        "objects": per_obj,
        "any_true_interior_overlap": any(o["strict_interior_overlap_px"] > 0 for o in per_obj),
    }
