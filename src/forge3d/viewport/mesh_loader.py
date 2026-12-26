"""Loads GLB/glTF/OBJ/STL models into flat GPU-ready numpy buffers and computes MeshStats."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.core.models import MeshStats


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


def _count_non_manifold_edges(mesh: trimesh.Trimesh) -> int:
    try:
        edges = mesh.edges_sorted
        if len(edges) == 0:
            return 0
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int(np.sum(counts != 2))
    except Exception:
        return 0


def _count_degenerate_faces(mesh: trimesh.Trimesh) -> int:
    try:
        areas = mesh.area_faces
        return int(np.sum(areas < 1e-10))
    except Exception:
        return 0


def load_model_file(path: str | Path) -> LoadedModel:
    """Load a GLB, glTF, OBJ, or STL model with Trimesh into drawable buffers + stats."""
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Model file not found: {target}")

    scene_or_mesh: Any = trimesh.load(str(target), force="scene")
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
        geom = raw_geom.copy()
        geom.apply_transform(xform)
        faces = np.asarray(geom.faces, dtype=np.int32)
        verts = np.asarray(geom.vertices, dtype=np.float32)

        # Compute vertex normals for smooth shading
        try:
            vnorms = np.asarray(geom.vertex_normals, dtype=np.float32)
        except Exception:
            vnorms = np.zeros_like(verts)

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

        total_verts += int(len(verts))
        total_edges += int(len(geom.edges_unique)) if hasattr(geom, "edges_unique") else 0
        total_faces += int(len(faces))
        non_manifold += _count_non_manifold_edges(geom)
        degenerate += _count_degenerate_faces(geom)
        try:
            components += int(geom.body_count) if hasattr(geom, "body_count") else 1
        except Exception:
            components += 1
        all_watertight = all_watertight and bool(geom.is_watertight)

        b = geom.bounds
        if b is not None and b.shape == (2, 3):
            global_min = np.minimum(global_min, b[0].astype(np.float32))
            global_max = np.maximum(global_max, b[1].astype(np.float32))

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
