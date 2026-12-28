"""Automatic local visual & geometric fidelity validation (D12 offline autonomous QC).

Compares an original high-detail master GLB against a derived modular GLB (and optional
canonical multi-angle renders) without external APIs or cloud VLMs:
  - Geometry & proportion preservation (AABB ratios, triangle budget utilization, retained original %)
  - Protected-component nearest-surface deviation (pure NumPy chunked, zero scipy dependency)
  - Embedded PBR texture resolution & UV0 preservation (flags regressions from 2K down to <= 512px!)
  - Canonical render comparison (Silhouette IoU, CIELAB ΔE color consistency, Laplacian detail ratio)
  - Automatic rollback recommendation when fidelity drops below thresholds in Fidelity Hybrid mode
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

from forge3d.components.fidelity_texturing import audit_glb_textures
from forge3d.texturing.projection import extract_reference_foreground

logger = logging.getLogger(__name__)


class FidelityValidationReport(BaseModel):
    """Structured deterministic fidelity audit comparing original master vs modular output."""

    status: str = "passed"  # "passed" | "passed_with_warnings" | "regression_detected"
    reconstruction_profile: str = "fidelity_hybrid"
    original_glb_path: str = ""
    derived_glb_path: str = ""
    original_triangles: int = 0
    derived_triangles: int = 0
    preserved_original_triangles: int = 0
    geometry_retention_pct: float = 0.0
    budget_target_triangles: int = 60000
    budget_utilization_ratio: float = 0.0
    bbox_extent_ratio: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    original_textures: dict[str, Any] = Field(default_factory=dict)
    derived_textures: dict[str, Any] = Field(default_factory=dict)
    protected_surface_p50: float | None = None
    protected_surface_p95: float | None = None
    silhouette_iou_by_view: dict[str, float] = Field(default_factory=dict)
    silhouette_iou_mean: float | None = None
    color_delta_e_mean: float | None = None
    laplacian_detail_ratio_mean: float | None = None
    warnings: list[str] = Field(default_factory=list)
    regression_reasons: list[str] = Field(default_factory=list)
    should_rollback: bool = False
    d12_attribution: str = "detected_automatically_by_forge3d"


def _load_scene_nodes_verts(glb_path: Path) -> tuple[np.ndarray, int, dict[str, np.ndarray]]:
    """Load merged vertices, total triangle count, and per-logical-node vertices."""
    loaded = trimesh.load(str(glb_path), process=False)
    merged: list[np.ndarray] = []
    by_node: dict[str, list[np.ndarray]] = {}
    tris = 0
    if isinstance(loaded, trimesh.Scene):
        for nname in loaded.graph.nodes_geometry:
            xf, gname = loaded.graph[nname]
            geom = loaded.geometry.get(gname)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.vertices) == 0:
                continue
            pts = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), xf)
            merged.append(pts)
            tris += int(len(geom.faces))
            # Strip glTF multi-material primitive suffix (_0, _1)
            base_node = nname.split(".")[0]
            by_node.setdefault(base_node, []).append(pts)
    elif isinstance(loaded, trimesh.Trimesh):
        pts = np.asarray(loaded.vertices, dtype=np.float64)
        merged.append(pts)
        tris = int(len(loaded.faces))
        by_node["root"] = [pts]
    if not merged:
        return np.zeros((0, 3), dtype=np.float64), 0, {}
    out_nodes = {k: np.vstack(v) for k, v in by_node.items()}
    return np.vstack(merged), tris, out_nodes


def _chunked_nn_dist(query_pts: np.ndarray, ref_pts: np.ndarray, *, max_q: int = 1200, max_r: int = 8000) -> np.ndarray:
    """Pure NumPy chunked nearest-vertex distance (zero scipy dependency, O(Q*R/chunk))."""
    if len(query_pts) == 0 or len(ref_pts) == 0:
        return np.zeros(0, dtype=np.float64)
    q = query_pts[:: max(1, len(query_pts) // max_q)]
    r = ref_pts[:: max(1, len(ref_pts) // max_r)]
    dists = np.empty(len(q), dtype=np.float64)
    bs = 128
    for i in range(0, len(q), bs):
        qb = q[i : i + bs]
        diff = qb[:, None, :] - r[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        dists[i : i + len(qb)] = np.sqrt(np.min(d2, axis=1))
    return dists


def compare_canonical_renders(
    orig_renders: dict[str, str | Path],
    derived_renders: dict[str, str | Path],
) -> dict[str, Any]:
    """Compute per-view foreground Silhouette IoU, Lab ΔE color diff & Laplacian detail ratio."""
    ious: dict[str, float] = {}
    des: list[float] = []
    laps: list[float] = []
    for vn, op in orig_renders.items():
        dp = derived_renders.get(vn)
        if not dp or not Path(op).exists() or not Path(dp).exists():
            continue
        rgb_o, fg_o, _ = extract_reference_foreground(Path(op), erode_px=1)
        rgb_d, fg_d, _ = extract_reference_foreground(Path(dp), erode_px=1)
        if rgb_d.shape[:2] != rgb_o.shape[:2]:
            rgb_d = cv2.resize(rgb_d, (rgb_o.shape[1], rgb_o.shape[0]), interpolation=cv2.INTER_AREA)
            fg_d = cv2.resize(fg_d.astype(np.uint8), (rgb_o.shape[1], rgb_o.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        union = int(np.sum(fg_o | fg_d))
        if union > 0:
            ious[vn] = round(float(np.sum(fg_o & fg_d) / union), 4)
        inter = fg_o & fg_d
        if int(np.sum(inter)) >= 120:
            lab_o = cv2.cvtColor(rgb_o, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab_d = cv2.cvtColor(rgb_d, cv2.COLOR_RGB2LAB).astype(np.float32)
            de = np.linalg.norm(lab_o[inter] - lab_d[inter], axis=1)
            des.append(float(np.mean(de)))
            go = cv2.cvtColor(rgb_o, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gd = cv2.cvtColor(rgb_d, cv2.COLOR_RGB2GRAY).astype(np.float32)
            lo = float(np.var(cv2.Laplacian(go, cv2.CV_32F)[inter]))
            ld = float(np.var(cv2.Laplacian(gd, cv2.CV_32F)[inter]))
            if lo > 1e-4:
                laps.append(float(ld / lo))
    return {
        "silhouette_iou_by_view": ious,
        "silhouette_iou_mean": round(float(np.mean(list(ious.values()))), 4) if ious else None,
        "color_delta_e_mean": round(float(np.mean(des)), 2) if des else None,
        "laplacian_detail_ratio_mean": round(float(np.mean(laps)), 3) if laps else None,
    }


def evaluate_modular_fidelity(
    original_glb_path: str | Path,
    derived_glb_path: str | Path,
    *,
    reconstruction_profile: str = "fidelity_hybrid",
    blender_report: dict[str, Any] | None = None,
    target_triangle_budget: int = 60000,
    orig_renders: dict[str, str | Path] | None = None,
    derived_renders: dict[str, str | Path] | None = None,
    protected_node_hints: tuple[str, ...] = ("cargobody", "structure", "crossguard", "grip", "base", "upper"),
) -> FidelityValidationReport:
    """Audit geometry, UV/PBR texture resolution, protected surface deviation & optional render fidelity."""
    op = Path(original_glb_path).resolve()
    dp = Path(derived_glb_path).resolve()
    orig_tex = audit_glb_textures(op)
    der_tex = audit_glb_textures(dp)

    v_orig, t_orig, _ = _load_scene_nodes_verts(op)
    v_der, t_der, nodes_der = _load_scene_nodes_verts(dp)

    br = blender_report or {}
    preserved_tris = int(br.get("preserved_original_triangles", 0))
    retention_pct = float(br.get("geometry_retention_pct", round(100.0 * preserved_tris / max(t_orig, 1), 1)))

    if len(v_orig) > 0 and len(v_der) > 0:
        ext_o = np.maximum(v_orig.max(axis=0) - v_orig.min(axis=0), 1e-5)
        ext_d = np.maximum(v_der.max(axis=0) - v_der.min(axis=0), 1e-5)
        diag_o = float(np.linalg.norm(ext_o))
        prop_ratio = [round(float(ext_d[i] / ext_o[i]), 3) for i in range(3)]
    else:
        diag_o = 1.0
        prop_ratio = [0.0, 0.0, 0.0]

    # Measure nearest-surface deviation for preserved primary/protected component(s)
    prot_pts = []
    for k, pts in nodes_der.items():
        kl = k.lower()
        if any(h in kl for h in protected_node_hints) and "wheel" not in kl and "axle" not in kl and "bottle" not in kl and "blade" not in kl:
            prot_pts.append(pts)
    p50 = p95 = None
    if prot_pts and len(v_orig) > 0:
        qp = np.vstack(prot_pts)
        nn = _chunked_nn_dist(qp, v_orig) / max(diag_o, 1e-5)
        if len(nn):
            p50 = round(float(np.percentile(nn, 50)), 5)
            p95 = round(float(np.percentile(nn, 95)), 5)

    warnings: list[str] = []
    regressions: list[str] = []

    # Texture fidelity checks (only enforce strict retention in fidelity_hybrid!)
    if reconstruction_profile == "fidelity_hybrid":
        if orig_tex["images"] >= 2 and der_tex["images"] < 2:
            regressions.append(
                f"Embedded PBR textures lost during modular pass ({orig_tex['images']} -> {der_tex['images']})."
            )
        elif orig_tex["max_res"] >= 1024 and der_tex["max_res"] < 1024:
            regressions.append(
                f"Texture resolution regressed from {orig_tex['max_res']}px down to {der_tex['max_res']}px."
            )
        if not der_tex["has_uv0"]:
            regressions.append("Derived modular GLB is missing TEXCOORD_0 UVs.")

    # Geometry retention & proportion sanity
    if len(v_der) == 0 or t_der == 0:
        regressions.append("Derived modular GLB contains zero geometry.")
    elif reconstruction_profile == "fidelity_hybrid":
        if retention_pct < 25.0:
            warnings.append(
                f"Low original geometry retention ({retention_pct:.1f}%). Consider preserving more master components."
            )
        if max(prop_ratio) > 1.38 or min(prop_ratio) < 0.72:
            warnings.append(f"Overall proportion shift detected vs original: XYZ ratios={prop_ratio}.")
        if p95 is not None and p95 > 0.045:
            warnings.append(f"Protected component p95 deviation from original is elevated ({p95:.4f} * diag).")

    # Budget utilization (remember: budget is a max resource, not a hard floor!)
    budget_ratio = round(float(t_der / max(target_triangle_budget, 1)), 3)
    if budget_ratio > 1.35:
        warnings.append(f"Derived triangle count ({t_der:,}) exceeds target budget ({target_triangle_budget:,}) by >35%.")

    # Optional canonical render visual check
    r_cmp: dict[str, Any] = {}
    if orig_renders and derived_renders:
        r_cmp = compare_canonical_renders(orig_renders, derived_renders)
        iou_m = r_cmp.get("silhouette_iou_mean")
        if iou_m is not None and iou_m < 0.68 and reconstruction_profile == "fidelity_hybrid":
            regressions.append(f"Canonical silhouette IoU collapsed ({iou_m:.3f} < 0.68).")
        elif iou_m is not None and iou_m < 0.80:
            warnings.append(f"Moderate canonical silhouette shift (IoU={iou_m:.3f}); verify intended articulation changes.")

    status = "regression_detected" if regressions else ("passed_with_warnings" if warnings else "passed")
    return FidelityValidationReport(
        status=status,
        reconstruction_profile=reconstruction_profile,
        original_glb_path=str(op),
        derived_glb_path=str(dp),
        original_triangles=int(t_orig),
        derived_triangles=int(t_der),
        preserved_original_triangles=int(preserved_tris),
        geometry_retention_pct=round(retention_pct, 1),
        budget_target_triangles=int(target_triangle_budget),
        budget_utilization_ratio=budget_ratio,
        bbox_extent_ratio=prop_ratio,
        original_textures=orig_tex,
        derived_textures=der_tex,
        protected_surface_p50=p50,
        protected_surface_p95=p95,
        silhouette_iou_by_view=r_cmp.get("silhouette_iou_by_view") or {},
        silhouette_iou_mean=r_cmp.get("silhouette_iou_mean"),
        color_delta_e_mean=r_cmp.get("color_delta_e_mean"),
        laplacian_detail_ratio_mean=r_cmp.get("laplacian_detail_ratio_mean"),
        warnings=warnings,
        regression_reasons=regressions,
        should_rollback=bool(regressions),
    )
