"""Non-destructive feature-weighted baking proxy generation with immutable master guards."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image

from forge3d.blender.bridge import BlenderBridge
from forge3d.config.settings import atomic_write_text
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.schemas import ObjectProxyMetrics, ProxyConfig, ProxyResult

logger = logging.getLogger(__name__)


def _measure_silhouette_iou_from_renders(master_renders: dict[str, str], proxy_renders: dict[str, str]) -> dict[str, float]:
    ious: dict[str, float] = {}
    for vname, m_path in master_renders.items():
        p_path = proxy_renders.get(vname)
        if not p_path or not Path(m_path).exists() or not Path(p_path).exists():
            continue
        with Image.open(m_path) as im_m, Image.open(p_path) as im_p:
            am = np.asarray(im_m.convert("RGBA"))[:, :, 3] > 127
            ap = np.asarray(im_p.convert("RGBA"))[:, :, 3] > 127
        if am.shape != ap.shape:
            with Image.open(p_path) as im_p2:
                ap = np.asarray(im_p2.convert("RGBA").resize((am.shape[1], am.shape[0]), Image.Resampling.NEAREST))[:, :, 3] > 127
        if am.any() or ap.any():
            inter = float(np.sum(am & ap))
            union = float(np.sum(am | ap))
            ious[vname] = round(inter / max(1.0, union), 5)
        else:
            ious[vname] = 0.0
    return ious


def generate_versioned_proxy(
    bridge: BlenderBridge,
    master_glb_path: str | Path,
    output_dir: str | Path,
    config: ProxyConfig,
    *,
    proxy_name: str = "proxy",
    verify_immutable_sha: bool = True,
    render_silhouette_check: bool = False,
    silhouette_resolution: int = 512,
    timeout: float = 300.0,
) -> ProxyResult:
    """Generate an independently versioned decimated proxy leaving master_glb_path byte-identical."""
    src = Path(master_glb_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Master GLB not found: {src}")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_glb = out_dir / f"{proxy_name}.glb"
    diag_glb = (out_dir / f"{proxy_name}_dist_diag.glb") if config.export_distance_diag else None

    src_sha_before = compute_file_sha256(src)
    zones_payload = [z.model_dump(mode="json") for z in config.feature_protection_zones]

    raw = bridge.execute_tool(
        "generate_decimated_proxy",
        {
            "source_glb_path": str(src),
            "output_glb_path": str(out_glb),
            "target_triangles": int(config.target_triangles),
            "per_object_targets": config.per_object_targets,
            "min_object_triangles": int(config.min_object_triangles),
            "feature_protection_zones": zones_payload,
            "socket_positions_blender": config.socket_positions_blender,
            "vg_factor": float(config.vg_factor),
            "curvature_weight": float(config.curvature_weight),
            "sharp_edge_weight": float(config.sharp_edge_weight),
            "boundary_weight": float(config.boundary_weight),
            "dist_diag_glb_path": str(diag_glb) if diag_glb else "",
            "heat_max_dist_ratio": float(config.heat_max_dist_ratio),
            "merge_source_vertices": bool(config.merge_source_vertices),
        },
        timeout=timeout,
    )

    if verify_immutable_sha:
        src_sha_after = compute_file_sha256(src)
        if src_sha_after != src_sha_before:
            raise RuntimeError(f"IMMUTABLE MASTER MUTATED: {src} ({src_sha_before} != {src_sha_after})")

    out_sha = compute_file_sha256(out_glb)
    geo_report = inspect_mesh_geometry(out_glb)
    geo_summary = {
        "render_vertex_count": geo_report.render_vertex_count,
        "geometric_vertex_count": geo_report.geometric_vertex_count,
        "triangle_count": geo_report.triangle_count,
        "non_manifold_edges": geo_report.geometric_non_manifold_edge_count,
        "boundary_edges": geo_report.geometric_boundary_edge_count,
        "degenerate_triangles": geo_report.degenerate_triangle_count,
        "watertight": geo_report.geometric_watertight,
    }

    sil_ious: dict[str, float] = {}
    sil_mean: float | None = None
    if render_silhouette_check:
        sil_dir = out_dir / "_sil_check"
        views = ["front", "back", "left", "right"]
        m_res = bridge.execute_tool(
            "render_texture_proof_views",
            {
                "glb_path": str(src),
                "output_dir": str(sil_dir / "master"),
                "mode": "clay",
                "views": views,
                "resolution": int(silhouette_resolution),
                "transparent_bg": True,
                "file_prefix": "master",
            },
            timeout=180.0,
        )
        p_res = bridge.execute_tool(
            "render_texture_proof_views",
            {
                "glb_path": str(out_glb),
                "output_dir": str(sil_dir / "proxy"),
                "mode": "clay",
                "views": views,
                "resolution": int(silhouette_resolution),
                "fixed_bbox_min": m_res["bbox_min"],
                "fixed_bbox_max": m_res["bbox_max"],
                "transparent_bg": True,
                "file_prefix": proxy_name,
            },
            timeout=180.0,
        )
        sil_ious = _measure_silhouette_iou_from_renders(m_res["renders"], p_res["renders"])
        if sil_ious:
            sil_mean = round(sum(sil_ious.values()) / len(sil_ious), 5)

    rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    result = ProxyResult(
        source_glb_path=str(src),
        source_sha256=src_sha_before,
        output_glb_path=str(out_glb),
        output_sha256=out_sha,
        output_size_bytes=int(raw.get("output_size_bytes", out_glb.stat().st_size)),
        dist_diag_glb_path=str(raw.get("dist_diag_glb", "")),
        bbox_diagonal=float(raw.get("bbox_diagonal", 0.0)),
        object_count=int(raw.get("object_count", 0)),
        socket_count=int(raw.get("socket_count", 0)),
        total_high_verts=int(raw.get("total_high_verts", 0)),
        total_high_tris=int(raw.get("total_high_tris", 0)),
        total_proxy_verts=int(raw.get("total_proxy_verts", 0)),
        total_proxy_tris=int(raw.get("total_proxy_tris", 0)),
        total_reduction_ratio=float(raw.get("total_reduction_ratio", 0.0)),
        dist_mean=float(raw.get("dist_mean", 0.0)),
        dist_p50=float(raw.get("dist_p50", 0.0)),
        dist_p95=float(raw.get("dist_p95", 0.0)),
        dist_p99=float(raw.get("dist_p99", 0.0)),
        dist_max=float(raw.get("dist_max", 0.0)),
        dist_p95_pct_diag=float(raw.get("dist_p95_pct_diag", 0.0)),
        dist_max_pct_diag=float(raw.get("dist_max_pct_diag", 0.0)),
        silhouette_iou_by_view=sil_ious,
        silhouette_iou_mean=sil_mean,
        high_pairwise_overlaps=dict(raw.get("high_pairwise_overlaps") or {}),
        proxy_pairwise_overlaps=dict(raw.get("proxy_pairwise_overlaps") or {}),
        objects=[ObjectProxyMetrics.model_validate(o) for o in (raw.get("objects") or [])],
        independent_geo_summary=geo_summary,
        delimit_note=str(raw.get("delimit_note", "")),
        elapsed_seconds=float(raw.get("elapsed_seconds", 0.0)),
        peak_rss_mb=round(rss_mb, 2),
    )
    atomic_write_text(
        out_dir / f"{proxy_name}_manifest.json",
        json.dumps(result.model_dump(mode="json"), indent=2),
        keep_backup=False,
    )
    return result
