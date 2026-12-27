"""Universal asset-agnostic regional geometry pipeline (Milestone R3-A).

Builds directly on existing `ComponentWorkspaceManager`, `AssemblyService`,
`inspect_mesh_geometry`, `stage_cache`, and `generate_versioned_proxy` without duplicating
infrastructure or introducing any character/creature/asset-specific logic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.components.schemas import (
    AssemblyGraph,
    ComponentNode,
    RegionalGeometryBudget,
    RegionalGeometryQualityReport,
)
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.schemas import FeatureProtectionZone, ProxyConfig, ProxyResult
from forge3d.texturing.stage_cache import compute_r1_stage_cache_key

logger = logging.getLogger(__name__)


def _compute_vectorized_detail_metrics(mesh_path: Path) -> tuple[float, float, list[float]]:
    """Compute O(F log F) pure-NumPy surface detail richness (Laplacian & normal-variation p90).

    Normalized by bbox diagonal so high-res and decimated meshes compare directly at any scale.
    Zero SciPy dependency (never triggers Trimesh's O(V*F) fallback).
    """
    loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        return 0.0, 0.0, [0.0, 0.0, 0.0]

    v = np.asarray(loaded.vertices, dtype=np.float64)
    f = np.asarray(loaded.faces, dtype=np.int64)
    valid = np.all(np.isfinite(v), axis=1)
    if not valid.any():
        return 0.0, 0.0, [0.0, 0.0, 0.0]
    vmin = v[valid].min(axis=0)
    vmax = v[valid].max(axis=0)
    ext = vmax - vmin
    diag = max(float(np.linalg.norm(ext)), 1e-6)

    # 1. Uniform Laplacian displacement magnitude (pure np.bincount — O(F))
    n_v = len(v)
    deg = np.zeros(n_v, dtype=np.float64)
    nbr_sum = np.zeros((n_v, 3), dtype=np.float64)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ia, ib = f[:, a], f[:, b]
        np.add.at(deg, ia, 1.0)
        np.add.at(deg, ib, 1.0)
        np.add.at(nbr_sum, ia, v[ib])
        np.add.at(nbr_sum, ib, v[ia])
    ok = (deg > 0) & valid
    lap_norm = np.zeros(n_v, dtype=np.float64)
    if ok.any():
        diff = v[ok] - nbr_sum[ok] / deg[ok, None]
        lap_norm[ok] = np.linalg.norm(diff, axis=1) / diag
    lap_p90 = float(np.percentile(lap_norm[ok], 90)) if ok.any() else 0.0

    # 2. Adjacent-face dihedral normal variation (pure packed-int64 sort — O(F log F))
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fok = flen[:, 0] > 1e-12
    fn_u = np.where(fok[:, None], fn / np.maximum(flen, 1e-12), 0.0)

    e_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    e_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    f_id = np.tile(np.arange(len(f), dtype=np.int64), 3)
    lo = np.minimum(e_a, e_b)
    hi = np.maximum(e_a, e_b)
    key = (lo << np.int64(32)) | hi
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    fs = f_id[order]
    same = ks[:-1] == ks[1:]
    # Only consider manifold-like interior pairs (both faces non-degenerate)
    f1, f2 = fs[:-1][same], fs[1:][same]
    both_ok = fok[f1] & fok[f2]
    nvar_p90 = 0.0
    if both_ok.any():
        dots = np.clip(np.sum(fn_u[f1[both_ok]] * fn_u[f2[both_ok]], axis=1), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        nvar_p90 = float(np.percentile(angles_deg, 90))

    return round(lap_p90, 6), round(nvar_p90, 3), [round(float(x), 4) for x in ext]


def evaluate_regional_geometry_untextured(
    mesh_path: str | Path,
    *,
    source_normal_var_p90: float | None = None,
    silhouette_iou_by_view: dict[str, float] | None = None,
    assembly_boundary_compatible: bool | None = None,
    notes: str = "",
) -> RegionalGeometryQualityReport:
    """Evaluate a component or assembled mesh strictly from untextured geometry & topology."""
    mp = Path(mesh_path).resolve()
    if not mp.exists():
        raise FileNotFoundError(f"Mesh not found for untextured evaluation: {mp}")
    sha = compute_file_sha256(mp)
    geo = inspect_mesh_geometry(mp)
    lap_p90, nvar_p90, ext = _compute_vectorized_detail_metrics(mp)
    ratio = (
        round(nvar_p90 / max(source_normal_var_p90, 1e-4), 4)
        if source_normal_var_p90 is not None
        else None
    )
    sil_map = dict(silhouette_iou_by_view or {})
    sil_mean = round(sum(sil_map.values()) / len(sil_map), 4) if sil_map else None

    return RegionalGeometryQualityReport(
        mesh_path=str(mp),
        mesh_sha256=sha,
        vertex_count=int(geo.geometric_vertex_count or geo.render_vertex_count),
        triangle_count=int(geo.triangle_count),
        connected_components=int(geo.geometric_disconnected_components or geo.disconnected_components),
        floating_fragments=int(geo.geometric_small_floater_count),
        non_manifold_edges=int(geo.geometric_non_manifold_edge_count),
        boundary_edges=int(geo.geometric_boundary_edge_count),
        degenerate_triangles=int(geo.degenerate_triangle_count),
        inverted_normals=int(geo.geometric_inconsistent_normal_edge_count),
        watertight=bool(geo.geometric_watertight),
        bbox_extents=ext,
        surface_detail_laplacian_p90=lap_p90,
        surface_normal_variation_p90=nvar_p90,
        detail_retention_vs_source_ratio=ratio,
        silhouette_iou_by_view=sil_map,
        silhouette_iou_mean=sil_mean,
        assembly_boundary_compatible=assembly_boundary_compatible,
        notes=notes,
    )


def compute_regional_stage_key(
    node: ComponentNode,
    *,
    parent_sha256: str,
    stage_name: str,
    algo_version: str = "r3a_v1",
    extra_config: dict[str, Any] | None = None,
) -> str:
    """Content-addressed cache key covering mesh SHA, cut_spec, fit transform, strategy & budget."""
    cfg = {
        "component_id": node.component_id,
        "assembly_mode": node.assembly_mode,
        "region_strategy": node.region_strategy,
        "region_provenance": node.region_provenance,
        "geometry_budget": node.geometry_budget.model_dump(mode="json") if node.geometry_budget else None,
        "cut_spec": node.cut_spec.model_dump(mode="json") if node.cut_spec else None,
        "extra": extra_config or {},
    }
    xf = {
        "local": node.local_transform.model_dump(mode="json"),
        "fit": node.fit_transform.model_dump(mode="json") if node.fit_transform else None,
        "pivot_angle_deg": float(node.pivot_angle_deg),
    }
    return compute_r1_stage_cache_key(
        stage_name=stage_name,
        inputs_sha256={
            "component_active_sha256": node.active_sha256 or node.raw_sha256,
            "component_prepared_sha256": node.prepared_sha256,
            "parent_sha256": parent_sha256,
        },
        config_dict=cfg,
        algo_version=algo_version,
        transforms=xf,
    )


def invalidate_downstream_caches_on_replacement(
    graph: AssemblyGraph,
    component_id: str,
    new_mesh_sha256: str,
) -> dict[str, Any]:
    """Deterministically invalidate only affected downstream caches on component replacement.

    - `rigid_socket` with `independent_uv_space=True`: invalidates ONLY that component's UV/bake/
      projection/texture caches and explicitly preserves sibling & host caches bit-identically.
    - `seam_merge`: invalidates merged assembly proxy/UV/bake/projection/regional-fusion caches
      so stale textures can never be silently reused over modified geometry.
    """
    node = graph.nodes[component_id]
    old_version = node.downstream_cache_version
    new_version = f"sha:{new_mesh_sha256[:16]}"
    node.downstream_cache_version = new_version
    node.bake_source_sha256 = ""

    if node.assembly_mode == "rigid_socket" and node.independent_uv_space:
        invalidated_stages = [
            f"{component_id}:uv_unwrap",
            f"{component_id}:cycles_bake",
            f"{component_id}:projection",
            f"{component_id}:texture_set",
        ]
        preserved_ids = [cid for cid in graph.nodes if cid != component_id]
        preserved_stages = [
            f"{cid}:{st}"
            for cid in preserved_ids
            for st in ("uv_unwrap", "cycles_bake", "projection", "texture_set")
        ]
        scope = "component_isolated"
    else:
        graph.merged_cache_rel_path = None
        graph.merged_cache_sha256 = None
        invalidated_stages = [
            "assembly:proxy",
            "assembly:uv_unwrap",
            "assembly:cycles_bake",
            "assembly:projection",
            "assembly:regional_fusion",
        ]
        preserved_stages = [
            f"{cid}:raw_source"
            for cid in graph.nodes
            if cid != component_id
        ]
        scope = "merged_assembly"

    return {
        "component_id": component_id,
        "assembly_mode": node.assembly_mode,
        "invalidation_scope": scope,
        "previous_cache_version": old_version,
        "new_cache_version": new_version,
        "invalidated_stages": invalidated_stages,
        "preserved_stages": preserved_stages,
    }


def _zone_from_component_node(node: ComponentNode, full_bbox_min: list[float], full_bbox_max: list[float]) -> FeatureProtectionZone | None:
    """Derive a universal FeatureProtectionZone directly from ComponentNode metadata (zero hardcoding)."""
    budget = node.geometry_budget
    if budget is None or budget.priority_weight <= 1.0:
        return None
    bmin = list(full_bbox_min)
    bmax = list(full_bbox_max)
    if node.cut_spec is not None:
        cs = node.cut_spec
        if cs.selection_mode == "oriented_box":
            c = np.asarray(cs.box_center, dtype=np.float64)
            e = np.asarray(cs.box_extents, dtype=np.float64) * 0.55
            bmin = (c - e).tolist()
            bmax = (c + e).tolist()
        elif cs.selection_mode == "oriented_plane":
            # Protect the positive (or flipped negative) half-space bounded by full asset AABB
            orig = np.asarray(cs.plane_origin, dtype=np.float64)
            nrm = np.asarray(cs.plane_normal, dtype=np.float64)
            if abs(float(nrm[2])) >= max(abs(float(nrm[0])), abs(float(nrm[1]))):
                keep_pos = (nrm[2] > 0) != bool(cs.flip_side)
                if keep_pos:
                    bmin[2] = float(orig[2]) - 0.04
                else:
                    bmax[2] = float(orig[2]) + 0.04
            elif abs(float(nrm[1])) >= abs(float(nrm[0])):
                keep_pos = (nrm[1] > 0) != bool(cs.flip_side)
                if keep_pos:
                    bmin[1] = float(orig[1]) - 0.04
                else:
                    bmax[1] = float(orig[1]) + 0.04
    # Map RegionalGeometryBudget priority_weight (1.0..8.0] onto FeatureProtectionZone decimate weight [0.1..0.9]
    zone_w = min(0.9, max(0.1, (float(budget.priority_weight) - 1.0) / 2.2))
    return FeatureProtectionZone(
        label=f"{node.role_tag}_{node.component_id[-6:]}",
        bounds_min=[round(float(x), 4) for x in bmin],
        bounds_max=[round(float(x), 4) for x in bmax],
        weight=round(zone_w, 3),
        reason=f"RegionalGeometryBudget ({node.region_strategy}, prio={budget.priority_weight:.2f})",
    )


def generate_region_budget_proxy(
    bridge: Any,
    source_glb_path: str | Path,
    output_dir: str | Path,
    *,
    target_triangles: int,
    graph: AssemblyGraph | None = None,
    extra_zones: list[FeatureProtectionZone] | None = None,
    proxy_name: str = "region_budget_proxy",
    vg_factor: float = 0.85,
    render_silhouette_check: bool = False,
) -> ProxyResult:
    """Wrap existing `generate_versioned_proxy` using ComponentNode RegionalGeometryBudget weights."""
    src = Path(source_glb_path).resolve()
    m = trimesh.load(str(src), force="mesh", process=False)
    # Convert glTF Y-up bounds -> Blender Z-up bounds: (x, y, z)_bl = (x, -z, y)_gltf
    gv = np.asarray(m.vertices, dtype=np.float64)
    bv = np.stack([gv[:, 0], -gv[:, 2], gv[:, 1]], axis=1)
    bmin = bv.min(axis=0).tolist()
    bmax = bv.max(axis=0).tolist()

    zones: list[FeatureProtectionZone] = list(extra_zones or [])
    sockets_bl: list[list[float]] = []
    if graph is not None:
        for node in graph.nodes.values():
            z = _zone_from_component_node(node, bmin, bmax)
            if z is not None:
                zones.append(z)
        for sock in graph.sockets.values():
            sockets_bl.append([float(x) for x in sock.local_transform.position])

    cfg = ProxyConfig(
        target_triangles=int(target_triangles),
        feature_protection_zones=zones,
        socket_positions_blender=sockets_bl,
        vg_factor=float(vg_factor),
        curvature_weight=0.55,
        sharp_edge_weight=0.45,
        boundary_weight=0.65,
        export_distance_diag=True,
    )
    return generate_versioned_proxy(
        bridge,
        src,
        output_dir,
        cfg,
        proxy_name=proxy_name,
        verify_immutable_sha=True,
        render_silhouette_check=render_silhouette_check,
    )
