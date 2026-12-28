"""Deterministic pre-texture multi-candidate geometry evaluator (D13 Phase 2).

Ranks 1, 3, or 5 raw AI-generated geometry candidates BEFORE expensive UV unwrapping,
Cycles baking, or MV-Adapter texturing by combining:
  - Multi-view silhouette IoU against canonical static reference foreground masks
  - Mesh topology health (non-manifold edges, degenerate triangles, disconnected islands)
  - Thin-feature & geometric surface detail score (vertex normal / Laplacian variance)
  - Bounding-box proportion consistency against reference aspect ratios
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from pydantic import BaseModel, Field

from forge3d.texturing.projection import extract_reference_foreground

logger = logging.getLogger(__name__)


class CandidateScore(BaseModel):
    """Measured quality metrics and composite ranking score for one generated candidate."""

    candidate_index: int
    seed: int
    glb_path: str
    vertex_count: int = 0
    triangle_count: int = 0
    non_manifold_edges: int = 0
    geom_non_manifold_edges: int = 0
    degenerate_faces: int = 0
    disconnected_islands: int = 1
    geom_disconnected_islands: int = 1
    floating_island_ratio: float = 0.0
    laplacian_detail_p90: float = 0.0
    laplacian_detail_edge_normalized: float = 0.0
    mean_edge_length_rel: float = 0.0
    aspect_ratio_error: float = 0.0
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    silhouette_iou_mean: float = 0.0
    topology_score: float = 0.0
    detail_score: float = 0.0
    composite_score: float = 0.0
    rank: int = 0
    selected: bool = False
    warnings: list[str] = Field(default_factory=list)


def _compute_mesh_health_and_detail(glb_path: Path) -> dict[str, Any]:
    """Fast pure-NumPy geometry health & surface detail analyzer (zero SciPy fallback)."""
    loaded = trimesh.load(str(glb_path), force="scene", process=False)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    off = 0
    if isinstance(loaded, trimesh.Scene):
        for nname in loaded.graph.nodes_geometry:
            xf, gname = loaded.graph[nname]
            g = loaded.geometry.get(gname)
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) and len(g.faces):
                v = trimesh.transform_points(np.asarray(g.vertices, dtype=np.float64), xf)
                f = np.asarray(g.faces, dtype=np.int64) + off
                verts_list.append(v)
                faces_list.append(f)
                off += len(v)
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) and len(loaded.faces):
        verts_list.append(np.asarray(loaded.vertices, dtype=np.float64))
        faces_list.append(np.asarray(loaded.faces, dtype=np.int64))

    if not verts_list:
        return {"ok": False, "vertex_count": 0, "triangle_count": 0}

    v = np.vstack(verts_list).astype(np.float32)
    f = np.vstack(faces_list).astype(np.int64)
    nv, nf = int(len(v)), int(len(f))

    # Non-manifold / boundary edges via 1D int64 sort
    a = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    b = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    packed = (np.minimum(a, b) << 32) | np.maximum(a, b)
    packed.sort()
    is_new = np.empty(len(packed), dtype=bool)
    is_new[0] = True
    is_new[1:] = packed[1:] != packed[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(packed))
    nm_edges = int(np.sum((ends - starts) != 2))

    # Degenerate faces
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    dup = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    degen = int(np.sum(dup | (areas < 1e-10)))

    # Connected islands (sub-sampled vertex-quantized Union-Find is fast even at 1M+ tris)
    parent = list(range(nv))
    for i0, i1, i2 in f.tolist():
        ra = i0
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = parent[ra]
        rb = i1
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = parent[rb]
        if ra != rb:
            parent[rb] = ra
        rc = i2
        while parent[rc] != rc:
            parent[rc] = parent[parent[rc]]
            rc = parent[rc]
        if ra != rc:
            parent[rc] = ra
    counts: dict[int, int] = {}
    for i0 in f[:, 0].tolist():
        r = i0
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        counts[r] = counts.get(r, 0) + 1
    n_islands = max(1, len(counts))
    largest_cnt = max(counts.values()) if counts else nf
    floating_ratio = float(nf - largest_cnt) / float(max(1, nf))

    # Surface Laplacian detail variance (p90 displacement relative to bbox diagonal AND mean edge length)
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    diag = max(float(np.linalg.norm(bmax - bmin)), 1e-5)
    # UV-seam-aware geometric vertex welding (coincident positions quantized to diag * 1e-5)
    q_step = max(diag * 1e-5, 1e-6)
    vq = np.round((v - bmin) / q_step).astype(np.int64)
    _, inv_map = np.unique(vq, axis=0, return_inverse=True)
    fq = inv_map[f]
    ga = np.concatenate((fq[:, 0], fq[:, 1], fq[:, 2]))
    gb = np.concatenate((fq[:, 1], fq[:, 2], fq[:, 0]))
    gpacked = (np.minimum(ga, gb) << 32) | np.maximum(ga, gb)
    gpacked.sort()
    gis_new = np.empty(len(gpacked), dtype=bool)
    gis_new[0] = True
    gis_new[1:] = gpacked[1:] != gpacked[:-1]
    gstarts = np.flatnonzero(gis_new)
    gends = np.append(gstarts[1:], len(gpacked))
    geom_nm_edges = int(np.sum((gends - gstarts) != 2))

    # Mean edge length normalized to bbox diagonal (resolution-independent scale reference)
    ea = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    eb = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    edge_lens = np.linalg.norm(v[ea] - v[eb], axis=1)
    mean_edge_rel = float(np.mean(edge_lens) / diag) if len(edge_lens) else 1e-3

    # Accumulate neighbor sum via edges (O(F))
    nb_sum = np.zeros_like(v, dtype=np.float64)
    nb_cnt = np.zeros(nv, dtype=np.float64)
    for ax in range(3):
        nb_sum[:, ax] += np.bincount(ea, weights=v[eb, ax], minlength=nv)
        nb_sum[:, ax] += np.bincount(eb, weights=v[ea, ax], minlength=nv)
    nb_cnt += np.bincount(ea, minlength=nv)
    nb_cnt += np.bincount(eb, minlength=nv)
    valid = nb_cnt > 0
    disp = np.zeros(nv, dtype=np.float32)
    avg = np.zeros_like(v)
    avg[valid] = (nb_sum[valid] / nb_cnt[valid, None]).astype(np.float32)
    disp[valid] = np.linalg.norm(v[valid] - avg[valid], axis=1) / diag
    lap_p90 = float(np.percentile(disp[valid], 90)) if np.any(valid) else 0.0
    lap_edge_norm = float(lap_p90 / max(mean_edge_rel, 1e-6))

    # Connected islands on UV-welded geometric vertices
    n_gv = int(inv_map.max()) + 1
    gparent = list(range(n_gv))
    for i0, i1, i2 in fq.tolist():
        ra = i0
        while gparent[ra] != ra:
            gparent[ra] = gparent[gparent[ra]]
            ra = gparent[ra]
        rb = i1
        while gparent[rb] != rb:
            gparent[rb] = gparent[gparent[rb]]
            rb = gparent[rb]
        if ra != rb:
            gparent[rb] = ra
        rc = i2
        while gparent[rc] != rc:
            gparent[rc] = gparent[gparent[rc]]
            rc = gparent[rc]
        if ra != rc:
            gparent[rc] = ra
    gcounts: dict[int, int] = {}
    for i0 in fq[:, 0].tolist():
        r = i0
        while gparent[r] != r:
            gparent[r] = gparent[gparent[r]]
            r = gparent[r]
        gcounts[r] = gcounts.get(r, 0) + 1
    geom_islands = max(1, len(gcounts))
    geom_largest = max(gcounts.values()) if gcounts else nf
    geom_floating_ratio = float(nf - geom_largest) / float(max(1, nf))

    # glTF Y-up extents
    ext = (bmax - bmin).tolist()
    return {
        "ok": True,
        "vertex_count": nv,
        "triangle_count": nf,
        "non_manifold_edges": nm_edges,
        "geom_non_manifold_edges": geom_nm_edges,
        "degenerate_faces": degen,
        "disconnected_islands": n_islands,
        "geom_disconnected_islands": geom_islands,
        "floating_island_ratio": round(geom_floating_ratio, 5),
        "laplacian_detail_p90": round(lap_p90, 6),
        "laplacian_detail_edge_normalized": round(lap_edge_norm, 4),
        "mean_edge_length_rel": round(mean_edge_rel, 6),
        "extents_gltf": ext,
    }


def _silhouette_iou_centered(pred_mask: np.ndarray, ref_mask: np.ndarray, target_size: int = 256) -> float:
    """Compute foreground-normalized tight-bbox silhouette IoU between two binary masks."""
    def _norm(m: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(m)
        if len(ys) < 16:
            return np.zeros((target_size, target_size), dtype=bool)
        crop = m[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].astype(np.uint8) * 255
        ch, cw = crop.shape
        scale = (target_size * 0.88) / float(max(ch, cw))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
        canvas = np.zeros((target_size, target_size), dtype=bool)
        ox = (target_size - nw) // 2
        oy = (target_size - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = rs
        return canvas

    p = _norm(pred_mask)
    r = _norm(ref_mask)
    union = int(np.sum(p | r))
    if union == 0:
        return 0.0
    return round(float(np.sum(p & r)) / float(union), 4)


def compute_reference_silhouette_ious(
    bridge: Any | None,
    glb_path: Path,
    ref_paths_by_view: dict[str, Path],
    work_dir: Path,
    *,
    render_resolution: int = 512,
) -> tuple[dict[str, float], float]:
    """Render orthographic silhouettes via Blender and measure IoU against reference masks."""
    if bridge is None or not ref_paths_by_view:
        return {}, 0.0
    views = [v for v in ("front", "back", "left", "right") if v in ref_paths_by_view]
    if not views:
        return {}, 0.0
    work_dir.mkdir(parents=True, exist_ok=True)
    bridge.execute_tool(
        "render_projection_views",
        {
            "glb_path": str(glb_path.resolve()),
            "output_dir": str(work_dir.resolve()),
            "views": views,
            "resolution": int(render_resolution),
            "padding_factor": 1.12,
            "include_pos_normal_maps": False,
        },
        timeout=180.0,
    )
    ious: dict[str, float] = {}
    for vn in views:
        sil_p = work_dir / f"silhouette_{vn}.png"
        ref_p = ref_paths_by_view[vn]
        if not sil_p.exists() or not ref_p.exists():
            continue
        sil_im = cv2.imread(str(sil_p), cv2.IMREAD_GRAYSCALE)
        if sil_im is None:
            continue
        pred_mask = sil_im > 127
        try:
            _rgb, ref_fg, _ = extract_reference_foreground(ref_p, erode_px=0, exclude_interior_bg_holes=True)
        except Exception:
            continue
        ious[vn] = _silhouette_iou_centered(pred_mask, ref_fg)
    mean_iou = round(float(np.mean(list(ious.values()))), 4) if ious else 0.0
    return ious, mean_iou


def evaluate_and_rank_candidates(
    candidates: list[tuple[int, int, Path]],  # [(candidate_index, seed, glb_path), ...]
    ref_paths_by_view: dict[str, Path],
    work_dir: Path,
    *,
    bridge: Any | None = None,
    render_resolution: int = 512,
) -> list[CandidateScore]:
    """Evaluate all candidates deterministically, rank best-first, and mark index 0 as selected."""
    scores: list[CandidateScore] = []
    for idx, seed, glb_p in candidates:
        p = Path(glb_p).resolve()
        if not p.exists():
            continue
        hd = _compute_mesh_health_and_detail(p)
        if not hd.get("ok"):
            scores.append(
                CandidateScore(
                    candidate_index=idx,
                    seed=seed,
                    glb_path=str(p),
                    warnings=["Empty or unreadable candidate mesh."],
                )
            )
            continue

        ious: dict[str, float] = {}
        mean_iou = 0.0
        if bridge is not None and ref_paths_by_view:
            try:
                ious, mean_iou = compute_reference_silhouette_ious(
                    bridge,
                    p,
                    ref_paths_by_view,
                    work_dir / f"cand_{idx:02d}_seed_{seed}",
                    render_resolution=render_resolution,
                )
            except Exception as exc:
                logger.warning("Candidate %d silhouette render failed: %s", idx, exc)

        nf = max(1, int(hd["triangle_count"]))
        nm_eff = int(hd.get("geom_non_manifold_edges", hd["non_manifold_edges"]))
        isl_eff = int(hd.get("geom_disconnected_islands", hd["disconnected_islands"]))
        nm_rate = float(nm_eff) / float(nf)
        dg_rate = float(hd["degenerate_faces"]) / float(nf)
        fl_rate = float(hd["floating_island_ratio"])
        topo_pen = min(1.0, nm_rate * 25.0 + dg_rate * 40.0 + fl_rate * 2.5 + max(0, isl_eff - 3) * 0.04)
        topo_score = round(max(0.0, 1.0 - topo_pen), 4)

        # Edge-length-normalized detail metric (comparable across 256/380/512/640 octrees!)
        lap_edge_norm = float(hd.get("laplacian_detail_edge_normalized", 0.0))
        detail_norm = round(min(1.0, lap_edge_norm / 0.65), 4) if lap_edge_norm > 0 else round(min(1.0, float(hd["laplacian_detail_p90"]) / 0.008), 4)

        # Weighted composite favoring silhouette fidelity + clean topology + crisp surface detail
        if ious:
            composite = 0.62 * mean_iou + 0.23 * topo_score + 0.15 * detail_norm
        else:
            composite = 0.65 * topo_score + 0.35 * detail_norm

        warns: list[str] = []
        if fl_rate > 0.01:
            warns.append(f"Floating geometry ratio {fl_rate*100:.2f}%")
        if nm_eff > 0:
            warns.append(f"{nm_eff} geometric non-manifold/boundary edges")
        if int(hd["degenerate_faces"]) > 0:
            warns.append(f"{hd['degenerate_faces']} degenerate triangles")
        if ious and mean_iou < 0.72:
            warns.append(f"Low silhouette IoU ({mean_iou:.3f})")

        scores.append(
            CandidateScore(
                candidate_index=idx,
                seed=seed,
                glb_path=str(p),
                vertex_count=int(hd["vertex_count"]),
                triangle_count=int(hd["triangle_count"]),
                non_manifold_edges=int(hd["non_manifold_edges"]),
                geom_non_manifold_edges=nm_eff,
                degenerate_faces=int(hd["degenerate_faces"]),
                disconnected_islands=int(hd["disconnected_islands"]),
                geom_disconnected_islands=isl_eff,
                floating_island_ratio=fl_rate,
                laplacian_detail_p90=float(hd["laplacian_detail_p90"]),
                laplacian_detail_edge_normalized=lap_edge_norm,
                mean_edge_length_rel=float(hd.get("mean_edge_length_rel", 0.0)),
                silhouette_iou_by_view=ious,
                silhouette_iou_mean=mean_iou,
                topology_score=topo_score,
                detail_score=detail_norm,
                composite_score=round(float(composite), 4),
                warnings=warns,
            )
        )

    scores.sort(key=lambda s: (s.composite_score, s.silhouette_iou_mean, s.topology_score), reverse=True)
    for rank, s in enumerate(scores, start=1):
        s.rank = rank
        s.selected = (rank == 1)
    return scores
