"""Non-destructive geometry validation and optional working-copy cleanup for AI-generated meshes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from forge3d.generation.schemas import GeometryValidationReport


def _count_components_union_find(num_verts: int, faces: np.ndarray) -> int:
    """Fast zero-dependency connected component count using path-compressed Union-Find."""
    if num_verts <= 0 or len(faces) == 0:
        return 0
    parent = list(range(num_verts))
    for a, b, c in faces.tolist():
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

    used_verts = np.unique(faces[(faces >= 0) & (faces < num_verts)]).tolist()
    roots: set[int] = set()
    for v in used_verts:
        r = v
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        roots.add(r)
    return len(roots)


def _load_raw_mesh(path: Path) -> trimesh.Trimesh | None:
    """Load GLB/OBJ/STL without Trimesh altering vertices/faces (process=False)."""
    loaded = trimesh.load(str(path), force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        parts: list[trimesh.Trimesh] = []
        if loaded.graph and loaded.graph.nodes_geometry:
            for node_name in loaded.graph.nodes_geometry:
                xf, gname = loaded.graph[node_name]
                geom = loaded.geometry.get(gname)
                if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
                    copy = geom.copy()
                    copy.apply_transform(xf)
                    parts.append(copy)
        else:
            for geom in loaded.geometry.values():
                if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
                    parts.append(geom.copy())
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return trimesh.util.concatenate(parts)
    return None


def validate_generated_mesh(mesh_path: str | Path) -> GeometryValidationReport:
    """Inspect a generated mesh non-destructively and return detailed defects & stats."""
    target = Path(mesh_path).resolve()
    if not target.exists():
        return GeometryValidationReport(
            path=str(target),
            valid=False,
            is_empty=True,
            issues=[f"Mesh file does not exist: {target}"],
        )

    try:
        mesh = _load_raw_mesh(target)
    except Exception as exc:
        return GeometryValidationReport(
            path=str(target),
            valid=False,
            is_empty=True,
            issues=[f"Failed to parse mesh file: {exc}"],
        )

    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return GeometryValidationReport(
            path=str(target),
            valid=False,
            is_empty=True,
            issues=["Generated mesh is empty (0 vertices or 0 faces)."],
        )

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    finite_mask = np.isfinite(verts).all(axis=1)
    invalid_verts = int(np.sum(~finite_mask))

    issues: list[str] = []
    if invalid_verts > 0:
        issues.append(f"Contains {invalid_verts:,} non-finite (NaN/Inf) vertex coordinates.")

    # Degenerate faces: duplicate vertex indices or near-zero area
    dup_idx = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    if invalid_verts == 0:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        degen_count = int(np.sum(dup_idx | (areas < 1e-10)))
    else:
        degen_count = int(np.sum(dup_idx))
    if degen_count > 0:
        issues.append(f"Detected {degen_count:,} degenerate (zero-area/duplicate) triangles.")

    # Non-manifold edges (edges shared by != 2 faces) via fast 1D packed int64 sort
    non_manifold = 0
    try:
        if len(faces) > 0:
            a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
            b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
            emin = np.minimum(a, b)
            emax = np.maximum(a, b)
            packed = (emin << 32) | emax
            packed.sort()
            is_new = np.empty(len(packed), dtype=bool)
            is_new[0] = True
            is_new[1:] = packed[1:] != packed[:-1]
            starts = np.flatnonzero(is_new)
            ends = np.append(starts[1:], len(packed))
            non_manifold = int(np.sum((ends - starts) != 2))
            if non_manifold > 0:
                issues.append(f"Detected {non_manifold:,} non-manifold or boundary edges.")
    except Exception:
        pass

    # Disconnected components (zero-dependency Union-Find works even with process=False and no scipy)
    components = _count_components_union_find(len(verts), faces)
    if components > 1:
        issues.append(f"Mesh contains {components} disconnected components (may include floaters or intentional parts).")

    winding_ok: bool | None = None
    watertight: bool | None = None
    try:
        if invalid_verts == 0:
            winding_ok = bool(mesh.is_winding_consistent)
            watertight = bool(mesh.is_watertight)
            if not winding_ok:
                issues.append("Face winding/normal orientation is inconsistent.")
    except Exception:
        pass

    if invalid_verts == 0:
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        dims = bmax - bmin
        bounds_min = [round(float(x), 5) for x in bmin]
        bounds_max = [round(float(x), 5) for x in bmax]
        dimensions = [round(float(x), 5) for x in dims]
        if max(dimensions) < 1e-5:
            issues.append("Bounding box dimensions are near zero.")
    else:
        bounds_min = [0.0, 0.0, 0.0]
        bounds_max = [0.0, 0.0, 0.0]
        dimensions = [0.0, 0.0, 0.0]

    valid = (invalid_verts == 0) and (len(faces) > 0) and (max(dimensions) >= 1e-5)
    return GeometryValidationReport(
        path=str(target),
        valid=valid,
        is_empty=False,
        vertex_count=int(len(verts)),
        face_count=int(len(faces)),
        triangle_count=int(len(faces)),
        invalid_vertex_count=invalid_verts,
        degenerate_face_count=degen_count,
        disconnected_components=components,
        non_manifold_edge_count=non_manifold,
        winding_consistent=winding_ok,
        watertight=watertight,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        dimensions=dimensions,
        issues=issues,
    )


def create_optional_cleaned_copy(
    raw_mesh_path: str | Path,
    dest_mesh_path: str | Path,
    min_component_ratio: float = 0.01,
) -> GeometryValidationReport:
    """Create a conservatively cleaned working copy WITHOUT modifying raw_mesh_path or decimating detail."""
    src = Path(raw_mesh_path).resolve()
    dst = Path(dest_mesh_path).resolve()
    if src == dst:
        raise ValueError("Refusing to overwrite raw generated mesh; choose a separate working copy path.")

    mesh = _load_raw_mesh(src)
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Cannot clean empty mesh: {src}")

    # Remove non-finite vertices and associated faces
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.isfinite(verts).all():
        good_v = np.isfinite(verts).all(axis=1)
        keep_f = good_v[mesh.faces].all(axis=1)
        mesh.update_faces(keep_f)
        mesh.remove_unreferenced_vertices()

    # Remove zero-area / duplicate faces
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()

    # Optionally drop only tiny disconnected floaters (< min_component_ratio of largest island)
    if min_component_ratio > 0.0:
        try:
            parts = mesh.split(only_watertight=False)
        except Exception:
            parts = []
        if len(parts) > 1:
            max_faces = max(len(p.faces) for p in parts)
            threshold = max(4, int(max_faces * min_component_ratio))
            kept = [p for p in parts if len(p.faces) >= threshold]
            if kept:
                mesh = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
        elif not parts:
            # Pure Union-Find fallback without scipy/networkx
            n_verts = len(mesh.vertices)
            parent = list(range(n_verts))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for f in mesh.faces:
                ra, rb, rc = _find(int(f[0])), _find(int(f[1])), _find(int(f[2]))
                parent[rb] = ra
                parent[rc] = ra

            groups: dict[int, list[int]] = {}
            for fi, f in enumerate(mesh.faces):
                r = _find(int(f[0]))
                groups.setdefault(r, []).append(fi)
            if len(groups) > 1:
                max_faces = max(len(flist) for flist in groups.values())
                threshold = max(4, int(max_faces * min_component_ratio))
                keep_idx = sorted(fi for flist in groups.values() if len(flist) >= threshold for fi in flist)
                if keep_idx:
                    mesh.update_faces(np.array(keep_idx, dtype=np.int64))
                    mesh.remove_unreferenced_vertices()

    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass

    dst.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(dst))
    return validate_generated_mesh(dst)
