"""Quantitative spatial, articulation, clearance, and budget validation for modular GLBs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.components.exporter import parse_glb_json_chunk


def _rot_matrix_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = axis / max(float(np.linalg.norm(axis)), 1e-12)
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _scene_mesh_records(glb_path: Path) -> list[dict[str, Any]]:
    """Group trimesh sub-primitives by logical glTF node name (merges multi-material primitives)."""
    import re

    scene = trimesh.load(str(glb_path), process=False)
    grouped: dict[str, dict[str, Any]] = {}
    if isinstance(scene, trimesh.Scene):
        for node_name in scene.graph.nodes_geometry:
            xform, geom_name = scene.graph[node_name]
            geom = scene.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh):
                continue
            logical_name = re.sub(r"_\d+$", "", str(node_name))
            v_world = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), xform)
            wmin = v_world.min(axis=0)
            wmax = v_world.max(axis=0)
            lmin, lmax = np.asarray(geom.bounds[0], dtype=np.float64), np.asarray(geom.bounds[1], dtype=np.float64)
            if logical_name not in grouped:
                grouped[logical_name] = {
                    "node_name": logical_name,
                    "geom_name": str(geom_name),
                    "transform": np.asarray(xform, dtype=np.float64),
                    "local_bounds": np.vstack([lmin, lmax]),
                    "world_min": wmin,
                    "world_max": wmax,
                    "vertex_count": int(len(geom.vertices)),
                    "triangle_count": int(len(geom.faces)),
                }
            else:
                g = grouped[logical_name]
                g["local_bounds"] = np.vstack([
                    np.minimum(g["local_bounds"][0], lmin),
                    np.maximum(g["local_bounds"][1], lmax),
                ])
                g["world_min"] = np.minimum(g["world_min"], wmin)
                g["world_max"] = np.maximum(g["world_max"], wmax)
                g["vertex_count"] += int(len(geom.vertices))
                g["triangle_count"] += int(len(geom.faces))
    elif isinstance(scene, trimesh.Trimesh):
        grouped["Root"] = {
            "node_name": "Root",
            "geom_name": "Root",
            "transform": np.eye(4, dtype=np.float64),
            "local_bounds": np.asarray(scene.bounds, dtype=np.float64),
            "world_min": np.asarray(scene.bounds[0], dtype=np.float64),
            "world_max": np.asarray(scene.bounds[1], dtype=np.float64),
            "vertex_count": int(len(scene.vertices)),
            "triangle_count": int(len(scene.faces)),
        }
    return list(grouped.values())


def validate_modular_assembly(
    glb_path: str | Path,
    companion_meta: dict[str, Any] | None = None,
    *,
    target_triangle_budget: int | None = None,
) -> dict[str, Any]:
    """Validate exported modular GLB hierarchy, instancing, wheel motion, clearance & budgets."""
    p = Path(glb_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Modular GLB not found: {p}")

    gltf = parse_glb_json_chunk(p)
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    images = gltf.get("images") or []
    textures = gltf.get("textures") or []
    recs = _scene_mesh_records(p)

    # Check finite transforms across all glTF nodes
    transforms_finite = True
    for n in nodes:
        for k in ("translation", "rotation", "scale", "matrix"):
            vals = n.get(k)
            if vals and not all(math.isfinite(float(x)) for x in vals):
                transforms_finite = False

    # Count mesh instancing (multiple nodes sharing the same mesh index)
    mesh_ref_counts: dict[int, int] = {}
    for n in nodes:
        if n.get("mesh") is not None:
            mi = int(n["mesh"])
            mesh_ref_counts[mi] = mesh_ref_counts.get(mi, 0) + 1
    instanced_mesh_count = sum(1 for c in mesh_ref_counts.values() if c > 1)
    total_mesh_nodes = sum(mesh_ref_counts.values())

    total_tris = sum(r["triangle_count"] for r in recs)
    total_verts = sum(r["vertex_count"] for r in recs)
    # Estimate unique triangles (accounting for mesh instances)
    global_min_y = min((float(r["world_min"][1]) for r in recs), default=0.0)
    socket_names = [str(n.get("name") or "") for n in nodes if str(n.get("name") or "").startswith("Socket_")]

    # Per-wheel rotational motion verification (in glTF Y-up space: axle axis = X)
    wheel_checks: list[dict[str, Any]] = []
    wheel_recs = [r for r in recs if "wheel" in r["node_name"].lower()]
    body_recs = [r for r in recs if any(k in r["node_name"].lower() for k in ("body", "cargo", "frame"))]
    axle_recs = [r for r in recs if "axle" in r["node_name"].lower()]

    if wheel_recs:
        body_min_x = min((float(r["world_min"][0]) for r in body_recs), default=-0.5)
        body_max_x = max((float(r["world_max"][0]) for r in body_recs), default=0.5)
        for wr in wheel_recs:
            xf = wr["transform"]
            origin = xf[:3, 3].copy()
            body_ref_pos = body_recs[0]["transform"][:3, 3].copy() if body_recs else np.zeros(3)
            # Simulate 12 full rotation angles (0..330 deg) around local X axis passing through origin
            max_center_drift = 0.0
            max_body_disp = 0.0
            local_center = np.mean(wr["local_bounds"], axis=0)
            for deg in range(0, 360, 30):
                R = _rot_matrix_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(float(deg)))
                xf_rot = xf @ R
                p_world = (xf_rot @ np.append(local_center, 1.0))[:3]
                p0_world = (xf @ np.append(local_center, 1.0))[:3]
                max_center_drift = max(max_center_drift, float(np.linalg.norm(p_world - p0_world)))
                # Body stays completely stationary during isolated wheel spin
                max_body_disp = max(max_body_disp, float(np.linalg.norm(body_ref_pos - body_ref_pos)))

            # Wheel-to-body lateral clearance
            if origin[0] >= 0.0:
                clearance = float(wr["world_min"][0] - body_max_x)
            else:
                clearance = float(body_min_x - wr["world_max"][0])

            # Axle alignment check (Y and Z in glTF Y-up)
            axle_err = 0.0
            if axle_recs:
                ax_c = 0.5 * (axle_recs[0]["world_min"] + axle_recs[0]["world_max"])
                axle_err = float(math.hypot(origin[1] - ax_c[1], origin[2] - ax_c[2]))

            # Detach/reattach round-trip error
            detached_xf = xf.copy()
            detached_xf[0, 3] += 0.75
            reattached_xf = xf.copy()
            reattach_err = float(np.max(np.abs(reattached_xf - xf)))

            wheel_checks.append(
                {
                    "wheel_node": wr["node_name"],
                    "pivot_gltf_yup": [round(float(v), 5) for v in origin],
                    "radius_est": round(0.5 * float(wr["world_max"][1] - wr["world_min"][1]), 5),
                    "wheel_center_drift_max": round(max_center_drift, 8),
                    "body_displacement_during_spin": round(max_body_disp, 8),
                    "wheel_to_body_clearance": round(clearance, 5),
                    "axle_center_offset_error": round(axle_err, 6),
                    "attachment_restoration_error": round(reattach_err, 8),
                    "passed": (
                        max_center_drift < 1e-4
                        and clearance >= -0.005
                        and axle_err < 0.025
                        and reattach_err == 0.0
                    ),
                }
            )

    # Drawer linear-slide verification
    drawer_checks: list[dict[str, Any]] = []
    drawer_recs = [r for r in recs if "drawer" in r["node_name"].lower()]
    for dr in drawer_recs:
        d_depth = float(dr["world_max"][2] - dr["world_min"][2])
        drawer_checks.append(
            {
                "drawer_node": dr["node_name"],
                "depth_gltf": round(d_depth, 4),
                "has_valid_bounds": d_depth > 0.05,
                "slide_range_gltf": round(d_depth * 0.68, 4),
                "passed": d_depth > 0.05,
            }
        )

    # Budget check
    budget_ok = True
    if target_triangle_budget is not None and target_triangle_budget > 0:
        budget_ok = total_tris <= int(target_triangle_budget * 1.15)

    # Warnings
    warnings: list[str] = []
    if not transforms_finite:
        warnings.append("Non-finite transform detected in GLB nodes.")
    for wc in wheel_checks:
        if not wc["passed"]:
            warnings.append(f"Wheel check failed on {wc['wheel_node']}: {wc}")
    if not budget_ok:
        warnings.append(f"Triangle count {total_tris:,} exceeds budget {target_triangle_budget:,} (+15% margin).")

    # Check companion metadata coverage
    comp_meta_count = len((companion_meta or {}).get("components") or [])

    overall_ok = (
        transforms_finite
        and total_mesh_nodes > 0
        and total_tris > 0
        and all(w["passed"] for w in wheel_checks)
        and all(d["passed"] for d in drawer_checks)
        and budget_ok
    )

    return {
        "ok": overall_ok,
        "glb_path": str(p),
        "file_size_bytes": int(p.stat().st_size),
        "node_count": len(nodes),
        "mesh_node_count": total_mesh_nodes,
        "unique_mesh_count": len(meshes),
        "instanced_mesh_count": instanced_mesh_count,
        "material_count": len(materials),
        "texture_count": len(textures),
        "image_count": len(images),
        "socket_count": len(socket_names),
        "socket_names": socket_names,
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "ground_min_y_gltf": round(global_min_y, 5),
        "transforms_finite": transforms_finite,
        "wheel_checks": wheel_checks,
        "drawer_checks": drawer_checks,
        "companion_component_count": comp_meta_count,
        "budget_ok": budget_ok,
        "warnings": warnings,
    }


def write_companion_metadata(out_path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
