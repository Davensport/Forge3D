"""Fast O(F) vectorized GLB/glTF/OBJ/STL mesh loader with zero SciPy fallback stalls."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.core.models import MeshStats
from forge3d.diagnostics.watchdog import log_stage

logger = logging.getLogger(__name__)


@dataclass
class SubMeshData:
    name: str
    positions: np.ndarray  # float32 (N, 3) triangle vertices (unindexed for crisp shading)
    normals: np.ndarray    # float32 (N, 3)
    color_rgba: tuple[float, float, float, float] = (0.72, 0.75, 0.78, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    material_name: str = "Default"
    vertex_count: int = 0
    face_count: int = 0


@dataclass
class LoadedModel:
    path: str
    submeshes: list[SubMeshData] = field(default_factory=list)
    stats: MeshStats = field(default_factory=MeshStats)

    @property
    def is_empty(self) -> bool:
        return len(self.submeshes) == 0


def _extract_material_props(geom: trimesh.Trimesh, fallback_name: str) -> tuple[tuple[float, float, float, float], float, float, str]:
    rgba = (0.72, 0.75, 0.78, 1.0)
    metallic = 0.0
    roughness = 0.5
    mat_name = fallback_name

    visual = getattr(geom, "visual", None)
    mat = getattr(visual, "material", None) if visual is not None else None
    if mat is not None:
        raw_name = getattr(mat, "name", None)
        if raw_name:
            mat_name = str(raw_name)
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None and len(bcf) >= 3:
            arr = np.asarray(bcf, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            a = float(arr[3]) if len(arr) >= 4 else 1.0
            rgba = (float(arr[0]), float(arr[1]), float(arr[2]), max(0.05, min(1.0, a)))
        else:
            diff = getattr(mat, "diffuse", None)
            if diff is not None and len(diff) >= 3:
                arr = np.asarray(diff, dtype=np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                a = float(arr[3]) if len(arr) >= 4 else 1.0
                rgba = (float(arr[0]), float(arr[1]), float(arr[2]), max(0.05, min(1.0, a)))
        mf = getattr(mat, "metallicFactor", None)
        if mf is not None:
            metallic = float(np.clip(mf, 0.0, 1.0))
        rf = getattr(mat, "roughnessFactor", None)
        if rf is not None:
            roughness = float(np.clip(rf, 0.05, 1.0))
        # Honor alphaMode='BLEND' hint if alpha is near 1.0 for glass materials
        if "glass" in mat_name.lower() and rgba[3] > 0.85:
            rgba = (rgba[0], rgba[1], rgba[2], 0.36)
    elif visual is not None and hasattr(visual, "main_color"):
        try:
            mc = np.asarray(visual.main_color, dtype=np.float32)
            if mc.size >= 3:
                mc = mc / 255.0 if mc.max() > 1.5 else mc
                rgba = (float(mc[0]), float(mc[1]), float(mc[2]), float(mc[3]) if mc.size >= 4 else 1.0)
        except Exception:
            pass

    return rgba, metallic, roughness, mat_name


def _compute_angle_weighted_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pure vectorized O(F) angle-weighted vertex normals using np.bincount (no SciPy required)."""
    n_verts = len(verts)
    if n_verts == 0 or len(faces) == 0:
        return np.zeros((n_verts, 3), dtype=np.float32)

    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]

    e10 = v1 - v0
    e20 = v2 - v0
    e21 = v2 - v1

    fn = np.cross(e10, e20)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), 0.0)

    def _unit_safe(vec: np.ndarray) -> np.ndarray:
        ln = np.linalg.norm(vec, axis=1, keepdims=True)
        return np.where(ln > 1e-12, vec / np.maximum(ln, 1e-12), 0.0)

    u10 = _unit_safe(e10)
    u20 = _unit_safe(e20)
    u21 = _unit_safe(e21)

    a0 = np.arccos(np.clip(np.sum(u10 * u20, axis=1), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum((-u10) * u21, axis=1), -1.0, 1.0))
    a2 = np.maximum(0.0, np.pi - a0 - a1)

    # Zero-angle degenerate faces contribute zero weight
    valid_face = (fn_len[:, 0] > 1e-12).astype(np.float32)
    weights = np.stack((a0 * valid_face, a1 * valid_face, a2 * valid_face), axis=1).ravel()
    idx_flat = f.ravel()

    nx = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 0], 3) * weights, minlength=n_verts)
    ny = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 1], 3) * weights, minlength=n_verts)
    nz = np.bincount(idx_flat, weights=np.repeat(fn_unit[:, 2], 3) * weights, minlength=n_verts)

    vn = np.stack((nx, ny, nz), axis=1).astype(np.float32)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    bad = vn_len[:, 0] <= 1e-8
    vn = vn / np.maximum(vn_len, 1e-8)
    if np.any(bad):
        vn[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return vn


def _fast_edge_and_manifold_stats(faces: np.ndarray) -> tuple[int, int]:
    """Return (unique_edge_count, non_manifold_or_boundary_edge_count) via 1D packed int64 sort."""
    if len(faces) == 0:
        return 0, 0
    f = np.asarray(faces, dtype=np.int64)
    a = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    b = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    emin = np.minimum(a, b)
    emax = np.maximum(a, b)
    packed = (emin << 32) | emax
    packed.sort()
    if len(packed) == 0:
        return 0, 0
    is_new = np.empty(len(packed), dtype=bool)
    is_new[0] = True
    is_new[1:] = packed[1:] != packed[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.append(starts[1:], len(packed))
    counts = ends - starts
    return int(len(counts)), int(np.sum(counts != 2))


def _fast_degenerate_faces(verts: np.ndarray, faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    f = np.asarray(faces, dtype=np.int64)
    dup = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    v0 = verts[f[:, 0]]
    v1 = verts[f[:, 1]]
    v2 = verts[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    return int(np.sum(dup | (areas < 1e-10)))


def _count_components_fast(num_verts: int, faces: np.ndarray) -> int:
    """Fast path-compressed Union-Find over Python lists (zero SciPy/NetworkX dependency)."""
    if num_verts <= 0 or len(faces) == 0:
        return 0
    parent = list(range(num_verts))
    f_list = faces.tolist()
    for a, b, c in f_list:
        if 0 <= a < num_verts and 0 <= b < num_verts and 0 <= c < num_verts:
            ra = a
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            rb = b
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                parent[rb] = ra
            rc = c
            while parent[rc] != rc:
                parent[rc] = parent[parent[rc]]
                rc = parent[rc]
            if ra != rc:
                parent[rc] = ra

    used = np.unique(faces[(faces >= 0) & (faces < num_verts)]).tolist()
    roots: set[int] = set()
    for v in used:
        r = v
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots.add(r)
    return len(roots)


def load_model_file(path: str | Path) -> LoadedModel:
    """Load a GLB, glTF, OBJ, or STL model rapidly without triggering Trimesh SciPy fallbacks."""
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Model file not found: {target}")

    with log_stage(logger, "mesh_load_cpu", target.name):
        scene_or_mesh: Any = trimesh.load(str(target), force="scene", process=False)
        submeshes: list[SubMeshData] = []
        mat_names: set[str] = set()
        obj_names: list[str] = []

        total_verts = 0
        total_edges = 0
        total_faces = 0
        non_manifold = 0
        components = 0
        degenerate = 0
        all_watertight = True

        global_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float32)
        global_max = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float32)

        if isinstance(scene_or_mesh, trimesh.Scene):
            geometries: list[tuple[str, trimesh.Trimesh, np.ndarray]] = []
            if scene_or_mesh.graph and scene_or_mesh.graph.nodes_geometry:
                for node_name in scene_or_mesh.graph.nodes_geometry:
                    transform, geom_name = scene_or_mesh.graph[node_name]
                    geom = scene_or_mesh.geometry.get(geom_name)
                    if isinstance(geom, trimesh.Trimesh):
                        geometries.append((str(node_name), geom, np.asarray(transform, dtype=np.float64)))
            else:
                for geom_name, geom in scene_or_mesh.geometry.items():
                    if isinstance(geom, trimesh.Trimesh):
                        geometries.append((str(geom_name), geom, np.eye(4, dtype=np.float64)))
        elif isinstance(scene_or_mesh, trimesh.Trimesh):
            geometries = [(target.stem, scene_or_mesh, np.eye(4, dtype=np.float64))]
        else:
            geometries = []

        for node_name, raw_geom, xform in geometries:
            if len(raw_geom.vertices) == 0 or len(raw_geom.faces) == 0:
                continue
            raw_v = np.asarray(raw_geom.vertices, dtype=np.float64)
            faces = np.asarray(raw_geom.faces, dtype=np.int32)
            # Apply rigid/affine node transform without calling trimesh.copy() cache invalidation
            if np.allclose(xform, np.eye(4)):
                verts = np.ascontiguousarray(raw_v, dtype=np.float32)
            else:
                hom = raw_v @ xform[:3, :3].T + xform[:3, 3]
                verts = np.ascontiguousarray(hom, dtype=np.float32)

            vnorms = _compute_angle_weighted_normals(verts, faces)
            tri_pos = np.ascontiguousarray(verts[faces].reshape(-1, 3), dtype=np.float32)
            tri_norm = np.ascontiguousarray(vnorms[faces].reshape(-1, 3), dtype=np.float32)

            rgba, metallic, roughness, mat_name = _extract_material_props(raw_geom, node_name)
            mat_names.add(mat_name)
            obj_names.append(node_name)

            submeshes.append(
                SubMeshData(
                    name=node_name,
                    positions=tri_pos,
                    normals=tri_norm,
                    color_rgba=rgba,
                    metallic=metallic,
                    roughness=roughness,
                    material_name=mat_name,
                    vertex_count=int(len(verts)),
                    face_count=int(len(faces)),
                )
            )

            u_edges, nm_edges = _fast_edge_and_manifold_stats(faces)
            degen_f = _fast_degenerate_faces(verts, faces)
            total_verts += int(len(verts))
            total_edges += u_edges
            total_faces += int(len(faces))
            non_manifold += nm_edges
            degenerate += degen_f
            components += _count_components_fast(len(verts), faces)
            all_watertight = all_watertight and (nm_edges == 0 and len(faces) > 0)

            bmin_g = verts.min(axis=0)
            bmax_g = verts.max(axis=0)
            global_min = np.minimum(global_min, bmin_g)
            global_max = np.maximum(global_max, bmax_g)

        if submeshes and np.isfinite(global_min).all():
            bmin = [round(float(x), 5) for x in global_min]
            bmax = [round(float(x), 5) for x in global_max]
            dims = [round(float(global_max[i] - global_min[i]), 5) for i in range(3)]
        else:
            bmin = [0.0, 0.0, 0.0]
            bmax = [0.0, 0.0, 0.0]
            dims = [0.0, 0.0, 0.0]
            all_watertight = False

        stats = MeshStats(
            source="trimesh",
            object_count=len(submeshes),
            vertex_count=total_verts,
            edge_count=total_edges,
            face_count=total_faces,
            triangle_count=total_faces,
            material_names=sorted(mat_names),
            object_names=obj_names,
            non_manifold_edges=non_manifold,
            disconnected_components=components,
            degenerate_faces=degenerate,
            watertight=all_watertight if submeshes else None,
            bounds_min=bmin,
            bounds_max=bmax,
            dimensions=dims,
        )
        return LoadedModel(path=str(target), submeshes=submeshes, stats=stats)
