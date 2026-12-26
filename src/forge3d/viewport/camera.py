"""Orbit/pan/zoom camera with perspective and orthographic projection matrices (Y-up)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = _normalize(target - eye)
    s = _normalize(np.cross(f, up))
    if np.linalg.norm(s) < 1e-6:
        s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def ortho_matrix(half_h: float, aspect: float, near: float, far: float) -> np.ndarray:
    half_w = half_h * max(aspect, 1e-4)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1.0 / max(half_w, 1e-5)
    m[1, 1] = 1.0 / max(half_h, 1e-5)
    m[2, 2] = -2.0 / max(far - near, 1e-5)
    m[2, 3] = -(far + near) / max(far - near, 1e-5)
    return m


VIEW_PRESETS: dict[str, tuple[float, float, str]] = {
    "front": (0.0, 0.0, "Front"),
    "back": (180.0, 0.0, "Back"),
    "left": (90.0, 0.0, "Left"),    # eye at +X looking -X (subject's anatomical Left)
    "right": (-90.0, 0.0, "Right"),  # eye at -X looking +X (subject's anatomical Right)
    "top": (0.0, 89.0, "Top"),
    "bottom": (0.0, -89.0, "Bottom"),
    "three_quarter": (35.0, 22.0, "3/4 View"),
}


@dataclass
class OrbitCamera:
    """Interactive Y-up orbit camera for the Forge3D studio viewport."""

    target: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.2, 0.0], dtype=np.float32))
    yaw_deg: float = 35.0
    pitch_deg: float = 22.0
    distance: float = 0.85
    fov_deg: float = 40.0
    orthographic: bool = False
    view_label: str = "3/4 View"
    near: float = 0.01
    far: float = 200.0

    def eye_position(self) -> np.ndarray:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp = math.cos(pitch)
        offset = np.array(
            [
                self.distance * cp * math.sin(yaw),
                self.distance * math.sin(pitch),
                self.distance * cp * math.cos(yaw),
            ],
            dtype=np.float32,
        )
        return self.target + offset

    def view_matrix(self) -> np.ndarray:
        eye = self.eye_position()
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(self.pitch_deg) > 85.0:
            yaw = math.radians(self.yaw_deg)
            sign = -1.0 if self.pitch_deg > 0 else 1.0
            up = np.array([sign * math.sin(yaw), 0.0, sign * math.cos(yaw)], dtype=np.float32)
        return look_at(eye, self.target, up)

    def projection_matrix(self, aspect: float) -> np.ndarray:
        if self.orthographic:
            half_h = max(0.05, self.distance * math.tan(math.radians(self.fov_deg) * 0.5))
            return ortho_matrix(half_h, aspect, self.near, self.far)
        return perspective_matrix(self.fov_deg, aspect, self.near, self.far)

    def orbit(self, dx: float, dy: float, sensitivity: float = 0.38) -> None:
        self.yaw_deg = (self.yaw_deg - dx * sensitivity) % 360.0
        self.pitch_deg = max(-89.0, min(89.0, self.pitch_deg + dy * sensitivity))
        self.view_label = "User"

    def pan(self, dx: float, dy: float) -> None:
        eye = self.eye_position()
        forward = _normalize(self.target - eye)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = _normalize(np.cross(forward, world_up))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = _normalize(np.cross(right, forward))
        scale = max(0.0005, self.distance * 0.0014)
        self.target = self.target - right * (dx * scale) + up * (dy * scale)

    def zoom(self, wheel_steps: float) -> None:
        factor = 0.88 ** wheel_steps
        self.distance = max(0.05, min(80.0, self.distance * factor))

    def set_preset(self, name: str) -> None:
        key = name.lower()
        if key not in VIEW_PRESETS:
            raise ValueError(f"Unknown view preset: {name}")
        yaw, pitch, label = VIEW_PRESETS[key]
        self.yaw_deg = yaw
        self.pitch_deg = pitch
        self.view_label = label

    def frame_bounds(self, bounds_min: list[float] | np.ndarray, bounds_max: list[float] | np.ndarray) -> None:
        bmin = np.asarray(bounds_min, dtype=np.float32)
        bmax = np.asarray(bounds_max, dtype=np.float32)
        center = (bmin + bmax) * 0.5
        extent = bmax - bmin
        radius = float(np.linalg.norm(extent)) * 0.5
        if radius < 1e-4:
            self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self.distance = 1.5
            return
        self.target = center
        half_fov = math.radians(self.fov_deg) * 0.5
        self.distance = max(0.15, (radius / max(math.sin(half_fov), 0.1)) * 1.18)
        self.near = max(0.002, self.distance * 0.005)
        self.far = max(25.0, self.distance * 40.0)
