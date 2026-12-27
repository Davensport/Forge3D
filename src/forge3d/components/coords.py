"""Centralized Blender Z-up <-> glTF Y-up coordinate and rotation conversion helpers.

Forge3D persists all component transforms, region cut specifications, attachment sockets,
and Blender IPC geometry strictly in Blender Z-up coordinates.
The OpenGL 3.3 Core viewport renders in glTF Y-up coordinates:
    glTF (x, y, z) = Blender (x, z, -y)
    Blender (x, y, z) = glTF (x, -z, y)
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def blender_point_to_gltf(p: Sequence[float]) -> list[float]:
    return [float(p[0]), float(p[2]), -float(p[1])]


def gltf_point_to_blender(p: Sequence[float]) -> list[float]:
    return [float(p[0]), -float(p[2]), float(p[1])]


def blender_vec_to_gltf(v: Sequence[float]) -> list[float]:
    return [float(v[0]), float(v[2]), -float(v[1])]


def gltf_vec_to_blender(v: Sequence[float]) -> list[float]:
    return [float(v[0]), -float(v[2]), float(v[1])]


def blender_aabb_to_gltf(
    bmin: Sequence[float],
    bmax: Sequence[float],
) -> tuple[list[float], list[float]]:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return (
        [min(x0, x1), min(z0, z1), min(-y1, -y0)],
        [max(x0, x1), max(z0, z1), max(-y1, -y0)],
    )


def gltf_aabb_to_blender(
    bmin: Sequence[float],
    bmax: Sequence[float],
) -> tuple[list[float], list[float]]:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    return (
        [min(x0, x1), min(-z1, -z0), min(y0, y1)],
        [max(x0, x1), max(-z1, -z0), max(y0, y1)],
    )


def normalize_vec3(v: Sequence[float], fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> list[float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    ln = math.sqrt(x * x + y * y + z * z)
    if ln < 1e-8:
        return [fallback[0], fallback[1], fallback[2]]
    return [x / ln, y / ln, z / ln]


def euler_deg_to_rot_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 3x3 XYZ Euler rotation matrix (right-handed, Blender standard)."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def euler_deg_to_quat_xyzw(rx_deg: float, ry_deg: float, rz_deg: float) -> list[float]:
    """Convert XYZ Euler angles (degrees) to normalized quaternion [x, y, z, w]."""
    hx = math.radians(rx_deg) * 0.5
    hy = math.radians(ry_deg) * 0.5
    hz = math.radians(rz_deg) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    qx = sx * cy * cz - cx * sy * sz
    qy = cx * sy * cz + sx * cy * sz
    qz = cx * cy * sz - sx * sy * cz
    qw = cx * cy * cz + sx * sy * sz
    ln = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if ln < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [qx / ln, qy / ln, qz / ln, qw / ln]


def quat_xyzw_to_rot_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    ln = math.sqrt(x * x + y * y + z * z + w * w)
    if ln < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / ln, y / ln, z / ln, w / ln
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_euler_deg(q: Sequence[float]) -> list[float]:
    """Convert quaternion [x, y, z, w] to XYZ Euler angles (degrees)."""
    r = quat_xyzw_to_rot_matrix(q)
    sy = -float(r[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        rx = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        rz = 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def normal_from_pitch_yaw_deg(pitch_deg: float, yaw_deg: float) -> list[float]:
    """Build a unit normal vector in Blender Z-up rotated from +Z by pitch (X) then yaw (Z).

    pitch_deg > 0 tilts the plane normal toward -Y (forward, canonical front).
    """
    rot = euler_deg_to_rot_matrix(float(pitch_deg), 0.0, float(yaw_deg))
    n = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normalize_vec3(n.tolist())


def pitch_yaw_deg_from_normal(normal: Sequence[float]) -> tuple[float, float]:
    """Inverse of normal_from_pitch_yaw_deg returning (pitch_deg, yaw_deg) in degrees."""
    nx, ny, nz = normalize_vec3(normal)
    horiz = math.sqrt(nx * nx + ny * ny)
    if horiz < 1e-6:
        return (0.0 if nz >= 0.0 else 180.0, 0.0)
    # rot_z(yaw) @ rot_x(pitch) @ [0, 0, 1] = [sin(yaw)*sin(pitch), -cos(yaw)*sin(pitch), cos(pitch)]
    pitch = math.degrees(math.atan2(horiz, nz))
    yaw = math.degrees(math.atan2(nx, -ny))
    return (pitch, yaw)


def basis_from_normal(normal: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an orthonormal right-handed basis (u, v, n) in Blender Z-up."""
    n = np.asarray(normalize_vec3(normal), dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v = np.cross(n, ref)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    u = np.cross(v, n)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    return u, v, n
