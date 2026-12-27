"""Pure-NumPy OpenGL 3.3 Core GL_LINES gizmo builders (Blender Z-up -> glTF Y-up).

All outputs are contiguous float32 arrays of shape (N, 7) containing [x, y, z, r, g, b, a].
Never relies on glLineWidth > 1.0 or legacy fixed-function calls.
"""

from __future__ import annotations

import math

import numpy as np

from forge3d.components.coords import (
    basis_from_normal,
    blender_point_to_gltf,
    blender_vec_to_gltf,
    euler_deg_to_rot_matrix,
)
from forge3d.components.schemas import AttachmentSocket, RegionCutSpec


def _seg(p0: np.ndarray, p1: np.ndarray, rgba: tuple[float, float, float, float]) -> list[tuple[float, ...]]:
    g0 = blender_point_to_gltf(p0.tolist())
    g1 = blender_point_to_gltf(p1.tolist())
    return [(*g0, *rgba), (*g1, *rgba)]


def build_plane_gizmo_lines(
    cut_spec: RegionCutSpec,
    *,
    grid_divisions: int = 4,
    border_rgba: tuple[float, float, float, float] = (0.18, 0.85, 0.78, 0.96),
    grid_rgba: tuple[float, float, float, float] = (0.18, 0.78, 0.72, 0.48),
    normal_rgba: tuple[float, float, float, float] = (0.98, 0.72, 0.20, 0.98),
) -> np.ndarray:
    """Build lines for an oriented 3D cut plane border, interior grid, and normal arrow."""
    origin = np.asarray(cut_spec.plane_origin, dtype=np.float64)
    n_dir = np.asarray(cut_spec.plane_normal, dtype=np.float64)
    if cut_spec.flip_side:
        n_dir = -n_dir
    u, v, n = basis_from_normal(n_dir.tolist())
    half = max(0.05, float(cut_spec.plane_preview_size) * 0.5)

    # Outer border
    c00 = origin - u * half - v * half
    c10 = origin + u * half - v * half
    c11 = origin + u * half + v * half
    c01 = origin - u * half + v * half
    verts: list[tuple[float, ...]] = []
    verts.extend(_seg(c00, c10, border_rgba))
    verts.extend(_seg(c10, c11, border_rgba))
    verts.extend(_seg(c11, c01, border_rgba))
    verts.extend(_seg(c01, c00, border_rgba))

    # Optional interior grid
    divs = max(2, int(grid_divisions))
    for i in range(1, divs):
        t = -half + (2.0 * half * i / divs)
        verts.extend(_seg(origin + u * t - v * half, origin + u * t + v * half, grid_rgba))
        verts.extend(_seg(origin - u * half + v * t, origin + u * half + v * t, grid_rgba))

    # Oriented normal arrow pointing into the extracted side
    arrow_len = half * 0.75
    tip = origin + n * arrow_len
    verts.extend(_seg(origin, tip, normal_rgba))
    head = arrow_len * 0.20
    verts.extend(_seg(tip, tip - n * head + u * (head * 0.45), normal_rgba))
    verts.extend(_seg(tip, tip - n * head - u * (head * 0.45), normal_rgba))
    verts.extend(_seg(tip, tip - n * head + v * (head * 0.45), normal_rgba))
    verts.extend(_seg(tip, tip - n * head - v * (head * 0.45), normal_rgba))

    return np.asarray(verts, dtype=np.float32)


def build_obb_gizmo_lines(
    cut_spec: RegionCutSpec,
    *,
    color_rgba: tuple[float, float, float, float] = (0.20, 0.86, 0.76, 0.96),
    axis_rgba: tuple[float, float, float, float] = (0.98, 0.74, 0.24, 0.82),
) -> np.ndarray:
    """Build lines for an oriented 3D bounding box (12 edges + center axes)."""
    center = np.asarray(cut_spec.box_center, dtype=np.float64)
    hx, hy, hz = [max(0.01, float(e) * 0.5) for e in cut_spec.box_extents]
    rot = euler_deg_to_rot_matrix(*cut_spec.box_rotation_euler_deg)

    local_corners = [
        np.array([-hx, -hy, -hz]), np.array([hx, -hy, -hz]),
        np.array([hx, hy, -hz]), np.array([-hx, hy, -hz]),
        np.array([-hx, -hy, hz]), np.array([hx, -hy, hz]),
        np.array([hx, hy, hz]), np.array([-hx, hy, hz]),
    ]
    world_corners = [center + rot @ lc for lc in local_corners]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    verts: list[tuple[float, ...]] = []
    for a, b in edges:
        verts.extend(_seg(world_corners[a], world_corners[b], color_rgba))

    # Center crosshair
    cx_len = min(hx, hy, hz) * 0.65
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        d = rot @ (axis * cx_len)
        verts.extend(_seg(center - d, center + d, axis_rgba))
    return np.asarray(verts, dtype=np.float32)


def _circle_segments(
    center: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
    steps: int = 32,
) -> list[tuple[float, ...]]:
    verts: list[tuple[float, ...]] = []
    pts = [
        center + (u * math.cos(2.0 * math.pi * i / steps) + v * math.sin(2.0 * math.pi * i / steps)) * radius
        for i in range(steps)
    ]
    for i in range(steps):
        verts.extend(_seg(pts[i], pts[(i + 1) % steps], rgba))
    return verts


def build_geodesic_gizmo_lines(
    cut_spec: RegionCutSpec,
    scene_diag: float = 2.0,
    *,
    color_rgba: tuple[float, float, float, float] = (0.98, 0.72, 0.22, 0.94),
) -> np.ndarray:
    """Build seed crosshair + 3 orthogonal radius rings for geodesic seed selection."""
    seeds = cut_spec.seed_points if cut_spec.seed_points else [cut_spec.plane_origin]
    radius = max(0.02, float(cut_spec.geodesic_radius_ratio) * max(0.1, float(scene_diag)))
    verts: list[tuple[float, ...]] = []
    ux = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    uy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for sp in seeds:
        c = np.asarray(sp, dtype=np.float64)
        cross = radius * 0.28
        verts.extend(_seg(c - ux * cross, c + ux * cross, (1.0, 0.35, 0.28, 0.98)))
        verts.extend(_seg(c - uy * cross, c + uy * cross, (0.30, 0.90, 0.50, 0.98)))
        verts.extend(_seg(c - uz * cross, c + uz * cross, (0.35, 0.65, 1.0, 0.98)))
        verts.extend(_circle_segments(c, ux, uy, radius, color_rgba, steps=28))
        verts.extend(_circle_segments(c, ux, uz, radius, color_rgba, steps=28))
        verts.extend(_circle_segments(c, uy, uz, radius, color_rgba, steps=28))
    return np.asarray(verts, dtype=np.float32) if verts else np.zeros((0, 7), dtype=np.float32)


def build_socket_gizmo_lines(
    socket: AttachmentSocket,
    *,
    ring_rgba: tuple[float, float, float, float] = (0.28, 0.92, 0.62, 0.96),
) -> np.ndarray:
    """Build interface circle + normal + XYZ triad for an AttachmentSocket."""
    pos = np.asarray(socket.local_transform.position, dtype=np.float64)
    u, v, n = basis_from_normal(socket.interface_normal)
    radius = max(0.03, float(socket.interface_radius or 0.08))
    verts: list[tuple[float, ...]] = []
    verts.extend(_circle_segments(pos, u, v, radius, ring_rgba, steps=28))
    axis_len = radius * 1.15
    verts.extend(_seg(pos, pos + u * (axis_len * 0.7), (0.95, 0.35, 0.35, 0.95)))
    verts.extend(_seg(pos, pos + v * (axis_len * 0.7), (0.35, 0.92, 0.45, 0.95)))
    verts.extend(_seg(pos, pos + n * axis_len, (0.98, 0.82, 0.25, 0.98)))
    return np.asarray(verts, dtype=np.float32)


def build_cut_spec_gizmo_lines(
    cut_spec: RegionCutSpec | None,
    *,
    scene_diag: float = 2.0,
    sockets: list[AttachmentSocket] | None = None,
) -> np.ndarray:
    """Combine active selection gizmo and optional socket gizmos into one (N, 7) GL_LINES array."""
    chunks: list[np.ndarray] = []
    if cut_spec is not None:
        if cut_spec.selection_mode == "oriented_plane":
            chunks.append(build_plane_gizmo_lines(cut_spec))
        elif cut_spec.selection_mode == "oriented_box":
            chunks.append(build_obb_gizmo_lines(cut_spec))
        elif cut_spec.selection_mode in ("geodesic_seed_radius", "connected_component"):
            chunks.append(build_geodesic_gizmo_lines(cut_spec, scene_diag=scene_diag))
    if sockets:
        for sock in sockets:
            chunks.append(build_socket_gizmo_lines(sock))
    non_empty = [c for c in chunks if c.size > 0]
    if not non_empty:
        return np.zeros((0, 7), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(non_empty, axis=0), dtype=np.float32)


def gltf_normal_from_blender(n: list[float]) -> list[float]:
    return blender_vec_to_gltf(n)
