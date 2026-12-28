"""Modern OpenGL 3.3 Core interactive 3D viewport (QOpenGLShaderProgram + VAOs + VBOs)."""

from __future__ import annotations

import ctypes
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt, QPoint, QRect, QThread, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from forge3d.core.models import MeshStats
from forge3d.diagnostics.watchdog import log_stage
from forge3d.viewport.camera import OrbitCamera
from forge3d.viewport.mesh_loader import LoadedModel, SubMeshData, load_model_file

logger = logging.getLogger(__name__)

ShadingMode = Literal["solid", "clay", "material", "wireframe", "normals", "curvature"]
LightingPreset = Literal[
    "neutral_studio",
    "sculpt_inspection",
    "soft_studio",
    "high_contrast",
    "original_material",
]
CompareMode = Literal["none", "ghost", "split", "wipe"]

LIGHTING_PRESET_IDS: dict[str, int] = {
    "neutral_studio": 0,
    "sculpt_inspection": 1,
    "soft_studio": 2,
    "high_contrast": 3,
    "original_material": 4,
}

_LINE_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_color;

uniform mat4 u_mvp;

out vec4 v_color;

void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_color = a_color;
}
"""

_LINE_FRAG_SRC = """#version 330 core
in vec4 v_color;
uniform float u_opacity;
out vec4 frag_color;

void main() {
    frag_color = vec4(v_color.rgb, v_color.a * u_opacity);
}
"""

_MESH_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_tangent;

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_norm;
out vec2 v_uv;
out vec4 v_tangent;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_norm = u_normal_mat * a_norm;
    v_uv = a_uv;
    v_tangent = vec4(normalize(u_normal_mat * a_tangent.xyz), a_tangent.w);
    gl_Position = u_vp * wp;
}
"""

_MESH_FRAG_SRC = """#version 330 core
in vec3 v_world_pos;
in vec3 v_norm;
in vec2 v_uv;
in vec4 v_tangent;

uniform vec3 u_cam_pos;
uniform vec4 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_normal_scale;
uniform vec3 u_emissive_factor;
uniform int u_has_base_tex;
uniform int u_has_normal_tex;
uniform int u_has_mr_tex;
uniform int u_has_ao_tex;
uniform int u_has_emissive_tex;
uniform float u_selected_highlight;
uniform int u_mode; // 0 = solid, 1 = material PBR, 2 = flat wireframe/ghost, 3 = normals, 4 = curvature, 5 = clay
uniform int u_lighting_preset; // 0=neutral_studio, 1=sculpt_inspection, 2=soft_studio, 3=high_contrast, 4=original_material
uniform float u_exposure;
uniform int u_alpha_mode; // 0=opaque, 1=mask, 2=blend
uniform float u_alpha_cutoff;

uniform sampler2D u_base_tex;
uniform sampler2D u_normal_tex;
uniform sampler2D u_orm_tex;
uniform sampler2D u_emissive_tex;

out vec4 frag_color;

const float PI = 3.14159265359;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float ndh = max(dot(N, H), 0.0);
    float ndh2 = ndh * ndh;
    float denom = ndh2 * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-6);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness) {
    float ndv = max(dot(N, V), 0.0);
    float ndl = max(dot(N, L), 0.0);
    return geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 studio_env_color(vec3 R, float roughness) {
    float t = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.14, 0.13, 0.12);
    vec3 horizon = vec3(0.38, 0.41, 0.46);
    vec3 zenith = vec3(0.55, 0.62, 0.72);
    vec3 env = (t < 0.5) ? mix(ground, horizon, t * 2.0) : mix(horizon, zenith, (t - 0.5) * 2.0);
    // Soft studio softbox lobes for metallic reflections
    float softbox1 = pow(max(dot(R, normalize(vec3(0.55, 0.65, 0.55))), 0.0), mix(48.0, 4.0, roughness));
    float softbox2 = pow(max(dot(R, normalize(vec3(-0.70, 0.42, 0.55))), 0.0), mix(24.0, 3.0, roughness));
    float softbox3 = pow(max(dot(R, normalize(vec3(0.10, 0.52, -0.84))), 0.0), mix(36.0, 4.0, roughness));
    env += vec3(1.15, 1.12, 1.06) * softbox1 * mix(0.85, 0.18, roughness);
    env += vec3(0.75, 0.84, 0.96) * softbox2 * mix(0.45, 0.12, roughness);
    env += vec3(0.68, 0.80, 0.88) * softbox3 * mix(0.55, 0.14, roughness);
    return env;
}

void main() {
    if (u_mode == 2) {
        frag_color = u_base_color;
        return;
    }

    float nlen = length(v_norm);
    vec3 N = (nlen > 1e-6) ? (v_norm / nlen) : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        N = -N;
    }

    // Apply tangent-space normal map in material & diagnostic modes
    if (u_has_normal_tex == 1 && (u_mode == 1 || u_mode == 3 || u_mode == 4)) {
        vec3 t_raw = v_tangent.xyz;
        float t_len = length(t_raw);
        if (t_len > 1e-5) {
            vec3 T = normalize(t_raw - N * dot(N, t_raw));
            vec3 B = cross(N, T) * (v_tangent.w < 0.0 ? -1.0 : 1.0);
            vec3 n_ts = texture(u_normal_tex, v_uv).xyz * 2.0 - 1.0;
            n_ts.xy *= u_normal_scale;
            float n_ts_len = length(n_ts);
            if (n_ts_len > 1e-5) {
                n_ts /= n_ts_len;
                N = normalize(T * n_ts.x + B * n_ts.y + N * n_ts.z);
            }
        }
    }

    if (u_mode == 3) {
        frag_color = vec4(N * 0.5 + 0.5, 1.0);
        return;
    }
    if (u_mode == 4) {
        vec3 dnx = dFdx(N);
        vec3 dny = dFdy(N);
        float k = clamp((length(dnx) + length(dny)) * 2.6, 0.0, 1.0);
        vec3 flat_col = vec3(0.18, 0.24, 0.31);
        vec3 ridge_col = vec3(0.22, 0.68, 0.66);
        vec3 peak_col = vec3(0.96, 0.62, 0.20);
        vec3 col = (k < 0.45) ? mix(flat_col, ridge_col, k / 0.45) : mix(ridge_col, peak_col, (k - 0.45) / 0.55);
        float rim = 0.25 + 0.75 * abs(N.z);
        frag_color = vec4(clamp(col * (0.65 + 0.35 * rim), 0.0, 1.0), 1.0);
        return;
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    bool is_mat = (u_mode == 1) && (u_lighting_preset != 1);
    bool is_clay = (u_mode == 5) || (u_mode == 1 && u_lighting_preset == 1);

    vec3 base_lin = vec3(0.46, 0.48, 0.52);
    float alpha = 1.0;
    float metallic = 0.0;
    float roughness = 0.54;
    float ao = 1.0;
    vec3 emissive_lin = vec3(0.0);

    if (is_mat) {
        vec4 tex_bc = (u_has_base_tex == 1) ? texture(u_base_tex, v_uv) : vec4(1.0);
        base_lin = srgb_to_linear(tex_bc.rgb) * srgb_to_linear(u_base_color.rgb);
        alpha = tex_bc.a * u_base_color.a;
        if (u_alpha_mode == 1 && alpha < u_alpha_cutoff) {
            discard;
        }
        vec3 orm = (u_has_ao_tex == 1 || u_has_mr_tex == 1) ? texture(u_orm_tex, v_uv).rgb : vec3(1.0, 1.0, 1.0);
        ao = (u_has_ao_tex == 1) ? mix(0.35, 1.0, orm.r) : 1.0;
        roughness = clamp(u_roughness * ((u_has_mr_tex == 1) ? orm.g : 1.0), 0.045, 1.0);
        metallic = clamp(u_metallic * ((u_has_mr_tex == 1) ? orm.b : 1.0), 0.0, 1.0);
        vec3 em_tex = (u_has_emissive_tex == 1) ? srgb_to_linear(texture(u_emissive_tex, v_uv).rgb) : vec3(1.0);
        emissive_lin = (u_has_emissive_tex == 1) ? (em_tex * max(u_emissive_factor, vec3(1.0))) : srgb_to_linear(u_emissive_factor);
    } else if (is_clay) {
        base_lin = srgb_to_linear(vec3(0.76, 0.69, 0.63));
        roughness = 0.42;
        metallic = 0.02;
    } else {
        base_lin = srgb_to_linear(vec3(0.70, 0.73, 0.77));
        roughness = 0.56;
        metallic = 0.0;
    }

    vec3 L0 = normalize(vec3(2.8, 4.2, 4.0));
    vec3 L1 = normalize(vec3(-3.6, 2.2, 2.0));
    vec3 L2 = normalize(vec3(0.6, 2.8, -4.4));

    vec3 lc0 = vec3(1.00, 0.97, 0.93) * 2.15;
    vec3 lc1 = vec3(0.70, 0.80, 0.95) * 1.15;
    vec3 lc2 = vec3(0.78, 0.88, 0.96) * 1.25;
    float ibl_strength = 0.82;

    if (u_lighting_preset == 1) {
        L0 = normalize(vec3(4.0, 2.4, 2.2));
        L1 = normalize(vec3(-3.8, -0.8, 2.6));
        L2 = normalize(vec3(-0.4, 3.8, -3.5));
        lc0 = vec3(1.06, 0.96, 0.88) * 2.40;
        lc1 = vec3(0.55, 0.62, 0.72) * 0.80;
        lc2 = vec3(0.78, 0.84, 0.92) * 1.35;
        ibl_strength = 0.55;
    } else if (u_lighting_preset == 2) {
        lc0 = vec3(0.98, 0.98, 0.97) * 1.55;
        lc1 = vec3(0.88, 0.91, 0.95) * 1.30;
        lc2 = vec3(0.80, 0.86, 0.92) * 1.05;
        ibl_strength = 1.05;
    } else if (u_lighting_preset == 3) {
        lc0 = vec3(1.10, 1.05, 0.98) * 3.10;
        lc1 = vec3(0.32, 0.40, 0.54) * 0.45;
        lc2 = vec3(0.76, 0.90, 0.96) * 1.65;
        ibl_strength = 0.38;
    } else if (u_lighting_preset == 4) {
        lc0 = vec3(1.00, 0.98, 0.95) * 2.00;
        lc1 = vec3(0.75, 0.82, 0.92) * 1.05;
        lc2 = vec3(0.80, 0.88, 0.96) * 1.10;
        ibl_strength = 0.92;
    }

    vec3 F0 = mix(vec3(0.04), base_lin, metallic);
    float ndv = max(dot(N, V), 0.0);

    vec3 Lo = vec3(0.0);
    vec3 lights[3] = vec3[3](L0, L1, L2);
    vec3 lcols[3] = vec3[3](lc0, lc1, lc2);
    for (int i = 0; i < 3; ++i) {
        vec3 L = lights[i];
        vec3 H = normalize(V + L);
        float ndl = max(dot(N, L), 0.0);
        if (ndl <= 0.0) {
            continue;
        }
        float NDF = distribution_ggx(N, H, roughness);
        float G = geometry_smith(N, V, L, roughness);
        vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);
        vec3 numerator = NDF * G * F;
        float denom = 4.0 * max(ndv, 1e-4) * max(ndl, 1e-4);
        vec3 specular = numerator / max(denom, 1e-4);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        Lo += (kD * base_lin / PI + specular) * lcols[i] * ndl;
    }

    // Studio hemisphere / reflection IBL approximation modulated by AO
    vec3 F_env = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - metallic);
    float hemi_t = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 irr = mix(vec3(0.20, 0.19, 0.18), vec3(0.62, 0.68, 0.78), hemi_t);
    vec3 R = reflect(-V, N);
    vec3 prefiltered = studio_env_color(R, roughness);
    vec3 ambient = (kD_env * base_lin * irr + F_env * prefiltered * 0.75) * ao * ibl_strength;

    vec3 color_lin = (ambient + Lo + emissive_lin) * clamp(u_exposure, 0.25, 3.0);

    // Subtle rim highlight when component is selected
    if (u_selected_highlight > 0.01) {
        float sel_rim = pow(1.0 - ndv, 2.5);
        color_lin = mix(color_lin, color_lin + vec3(0.95, 0.56, 0.10) * (0.14 + 0.52 * sel_rim), u_selected_highlight);
    }

    vec3 mapped = aces_tonemap(color_lin);
    vec3 final_srgb = linear_to_srgb(mapped);
    float fresnel_g = pow(1.0 - ndv, 3.0);
    float out_alpha = (is_mat && (u_alpha_mode == 2 || alpha < 0.96)) ? clamp(alpha + fresnel_g * 0.30, 0.16, 0.92) : 1.0;
    frag_color = vec4(clamp(final_srgb, 0.0, 1.0), out_alpha);
}
"""


@dataclass
class _GpuSubMesh:
    name: str
    vao: int
    vbo_pos: int
    vbo_norm: int
    vbo_uv: int
    vbo_tan: int
    vertex_count: int
    face_count: int
    raw_vertex_count: int
    color_rgba: tuple[float, float, float, float]
    metallic: float
    roughness: float
    normal_scale: float
    emissive_factor: tuple[float, float, float]
    alpha_mode: int
    alpha_cutoff: float
    tex_base: int = 0
    tex_normal: int = 0
    tex_orm: int = 0
    tex_emissive: int = 0
    has_ao: bool = False
    has_mr: bool = False
    bounds_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    centroid: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    material_name: str = ""


@dataclass
class _GpuModel:
    submeshes: list[_GpuSubMesh] = field(default_factory=list)
    owned_textures: list[int] = field(default_factory=list)


def _build_grid_data(extent: float = 1.2, step: float = 0.1) -> np.ndarray:
    """Build interleaved float32 array [x, y, z, r, g, b, a] for XZ ground grid."""
    verts: list[tuple[float, float, float, float, float, float, float]] = []
    count = int(round(extent / step))
    for i in range(-count, count + 1):
        c = i * step
        alpha = 0.30 if (i == 0 or i % 5 == 0) else 0.13
        col = (0.48, 0.53, 0.60, alpha)
        verts.append((c, 0.0, -extent, *col))
        verts.append((c, 0.0, extent, *col))
        verts.append((-extent, 0.0, c, *col))
        verts.append((extent, 0.0, c, *col))
    return np.asarray(verts, dtype=np.float32)


def _build_axes_data(extent: float = 1.2) -> np.ndarray:
    """Build interleaved float32 array [x, y, z, r, g, b, a] for XYZ center axes."""
    rx = (0.80, 0.32, 0.34, 0.88)
    rz = (0.32, 0.58, 0.88, 0.88)
    ry = (0.28, 0.78, 0.58, 0.84)
    verts = [
        (-extent, 0.0005, 0.0, *rx),
        (extent, 0.0005, 0.0, *rx),
        (0.0, 0.0005, -extent, *rz),
        (0.0, 0.0005, extent, *rz),
        (0.0, 0.0, 0.0, *ry),
        (0.0, 0.28, 0.0, *ry),
    ]
    return np.asarray(verts, dtype=np.float32)


def _build_bbox_lines(bmin: list[float], bmax: list[float], color: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
        (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    verts: list[tuple[float, float, float, float, float, float, float]] = []
    for a, b in edges:
        verts.append((*corners[a], *color))
        verts.append((*corners[b], *color))
    return np.asarray(verts, dtype=np.float32)


def _compile_program(vert_src: str, frag_src: str, name: str) -> QOpenGLShaderProgram:
    prog = QOpenGLShaderProgram()
    if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
        raise RuntimeError(f"{name} vertex shader compile failed: {prog.log()}")
    if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
        raise RuntimeError(f"{name} fragment shader compile failed: {prog.log()}")
    if not prog.link():
        raise RuntimeError(f"{name} shader link failed: {prog.log()}")
    return prog


class _ViewportOverlayWidget(QWidget):
    """Transparent mouse-passthrough overlay rendering HUD pills, split line, and reference image."""

    def __init__(self, parent: "GLViewportWidget") -> None:
        super().__init__(parent)
        self._vp = parent
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def _draw_hud_pill(self, painter: QPainter, x: int, y: int, text: str) -> None:
        font = QFont("Segoe UI", 8)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 14
        h = 21
        painter.setPen(QPen(QColor(46, 52, 61, 210), 1))
        painter.setBrush(QColor(20, 22, 24, 210))
        painter.drawRoundedRect(x, y, w, h, 4, 4)
        painter.setPen(QColor(214, 222, 230))
        painter.drawText(x + 7, y + h - 6, text)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            vp = self._vp
            if vp._ref_pixmap is not None and vp._ref_opacity > 0.01:
                painter.save()
                painter.setOpacity(vp._ref_opacity)
                scaled = vp._ref_pixmap.scaled(
                    max(1, self.width() - 40),
                    max(1, self.height() - 40),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                ox = (self.width() - scaled.width()) // 2
                oy = (self.height() - scaled.height()) // 2
                painter.drawPixmap(ox, oy, scaled)
                painter.restore()

            if vp.compare_mode == "split" and vp._compare_model is not None:
                mid_x = self.width() // 2
                painter.setPen(QPen(QColor(45, 156, 143, 220), 1.5))
                painter.drawLine(mid_x, 0, mid_x, self.height())
                self._draw_hud_pill(painter, 12, 12, vp._compare_before_label)
                self._draw_hud_pill(painter, mid_x + 12, 12, vp._compare_after_label)
            elif vp.compare_mode == "wipe" and vp._compare_model is not None:
                wipe_x = max(12, min(self.width() - 12, int(round(self.width() * vp.compare_wipe_ratio))))
                painter.setPen(QPen(QColor(53, 179, 164, 235), 2.0))
                painter.drawLine(wipe_x, 0, wipe_x, self.height())
                cy = self.height() // 2
                painter.setBrush(QColor(22, 26, 32, 235))
                painter.setPen(QPen(QColor(53, 179, 164, 240), 1.8))
                painter.drawEllipse(wipe_x - 11, cy - 11, 22, 22)
                painter.setPen(QColor(220, 230, 238))
                painter.drawText(wipe_x - 7, cy + 4, "⇄")
                self._draw_hud_pill(painter, 12, 12, vp._compare_before_label)
                after_lbl = vp._compare_after_label
                fm = painter.fontMetrics()
                aw = fm.horizontalAdvance(after_lbl) + 18
                self._draw_hud_pill(painter, max(12, self.width() - aw - 12), 12, after_lbl)
            else:
                proj = "Ortho" if vp.camera.orthographic else "Persp"
                mode_lbl = vp.shading_mode.title()
                preset_lbl = vp.lighting_preset.replace("_", " ").title()
                self._draw_hud_pill(
                    painter,
                    10,
                    10,
                    f"{vp.camera.view_label}  |  {proj}  |  {mode_lbl}  |  {preset_lbl} ({vp.exposure:.2f}×)",
                )
                if vp._ref_label and vp._ref_opacity > 0.01:
                    self._draw_hud_pill(painter, 10, 36, f"Ref: {vp._ref_label} ({int(vp._ref_opacity * 100)}%)")
                legend_parts: list[str] = []
                if vp.show_target_overlay and vp._target_boxes:
                    legend_parts.append(f"Target ({len(vp._target_boxes)})")
                if vp.show_protected_overlay and vp._protected_boxes:
                    legend_parts.append(f"Protected ({len(vp._protected_boxes)})")
                if vp.show_defect_overlays and vp._defect_boxes:
                    legend_parts.append(f"Defects ({len(vp._defect_boxes)})")
                if legend_parts:
                    self._draw_hud_pill(painter, 10, 62 if (vp._ref_label and vp._ref_opacity > 0.01) else 36, "Overlays: " + " · ".join(legend_parts))

            if vp._model and not vp._model.is_empty:
                s = vp._model.stats
                vis_st = vp.visible_and_selected_stats()
                if vis_st["visible_parts"] < vis_st["total_parts"] or vis_st["selected_parts"] > 0:
                    parts = [
                        f"Vis: {vis_st['visible_verts']:,}v | {vis_st['visible_tris']:,}t ({vis_st['visible_parts']}/{vis_st['total_parts']})"
                    ]
                    if vis_st["selected_parts"] > 0:
                        parts.append(f"Sel: {vis_st['selected_tris']:,}t ({vis_st['selected_parts']})")
                    parts.append(f"Tot: {s.vertex_count:,}v | {s.triangle_count:,}t")
                    stat_txt = "  •  ".join(parts)
                elif s.unique_triangle_count > 0 and s.unique_triangle_count < s.triangle_count:
                    stat_txt = (
                        f"{s.vertex_count:,} verts  |  {s.triangle_count:,} rendered ({s.unique_triangle_count:,} unique) tris  |  "
                        f"{s.object_count} obj  |  {len(s.material_names)} mat"
                    )
                else:
                    stat_txt = (
                        f"{s.vertex_count:,} verts  |  {s.triangle_count:,} tris  |  "
                        f"{s.object_count} obj  |  {len(s.material_names)} mat"
                    )
                self._draw_hud_pill(painter, 10, self.height() - 32, stat_txt)
            else:
                painter.setPen(QColor(156, 166, 178))
                font = QFont("Segoe UI", 9.5)
                painter.setFont(font)
                painter.drawText(
                    QRect(16, self.height() // 2 - 20, max(1, self.width() - 32), 40),
                    Qt.AlignmentFlag.AlignCenter,
                    "No mesh loaded — Import GLB/OBJ or run the Medieval Potion Bottle demo",
                )
        finally:
            painter.end()


class _MeshLoadThread(QThread):
    """Loads & converts a 3D mesh file into flat NumPy buffers strictly off the Qt GUI thread."""

    completed = Signal(int, object, str)  # req_id, LoadedModel | None, error_str

    def __init__(self, req_id: int, path: Path, parent=None) -> None:
        super().__init__(parent)
        self.req_id = req_id
        self.path = path
        self.setObjectName(f"MeshLoad-{req_id}")

    def run(self) -> None:
        threading.current_thread().name = f"MeshLoad-{self.req_id}"
        try:
            loaded = load_model_file(self.path)
            self.completed.emit(self.req_id, loaded, "")
        except Exception as exc:
            logger.exception("Async mesh load failed for %s", self.path)
            self.completed.emit(self.req_id, None, str(exc))


class GLViewportWidget(QOpenGLWidget):
    """Interactive OpenGL 3.3 Core studio viewport with shading, compare, and reference overlays."""

    model_loaded = Signal(object)  # MeshStats
    surface_point_picked = Signal(list)  # [x, y, z] in glTF Y-up
    submesh_clicked = Signal(str)  # submesh / GLB node name on clean left-click

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self.camera = OrbitCamera()
        self.shading_mode: ShadingMode = "material"
        self.lighting_preset: LightingPreset = "neutral_studio"
        self.exposure: float = 1.18
        self.show_grid: bool = True
        self.show_axes: bool = True
        self.grid_below_asset: bool = True
        self.grid_opacity: float = 0.75
        self.compare_mode: CompareMode = "none"
        self.compare_wipe_ratio: float = 0.5
        self._compare_before_label: str = "BEFORE (Checkpoint)"
        self._compare_after_label: str = "AFTER (Current)"
        self.show_target_overlay: bool = True
        self.show_protected_overlay: bool = True
        self.show_defect_overlays: bool = True

        self._model: LoadedModel | None = None
        self._compare_model: LoadedModel | None = None
        self._model_dirty = False
        self._compare_dirty = False
        self._highlight_bounds: tuple[list[float], list[float]] | None = None
        self._target_boxes: list[tuple[list[float], list[float]]] = []
        self._protected_boxes: list[tuple[list[float], list[float]]] = []
        self._defect_boxes: list[tuple[list[float], list[float]]] = []
        self._component_gizmo_lines: np.ndarray | None = None
        self._pivot_gizmo_lines: np.ndarray | None = None
        self.show_pivots: bool = False
        self._visible_submesh_names: set[str] | None = None
        self._selected_submesh_names: set[str] = set()
        self._submesh_transforms: dict[str, np.ndarray] = {}
        self.explode_factor: float = 0.0
        self.pick_mode: bool = False
        self._press_pos = QPoint()
        self._highlight_dirty = False
        self._highlight_vao: int = 0
        self._highlight_vbo: int = 0
        self._highlight_vertex_count: int = 0
        self._async_req_id = 0
        self._async_cmp_req_id = 0
        self._active_loaders: list[_MeshLoadThread] = []
        self._main_callbacks: dict[int, tuple[bool, Callable[[LoadedModel], None] | None, Callable[[str], None] | None]] = {}
        self._cmp_callbacks: dict[int, tuple[Callable[[LoadedModel], None] | None, Callable[[str], None] | None]] = {}

        self._gpu_model: _GpuModel | None = None
        self._gpu_compare: _GpuModel | None = None

        self._line_prog: QOpenGLShaderProgram | None = None
        self._mesh_prog: QOpenGLShaderProgram | None = None
        self._grid_vao: int = 0
        self._grid_vbo: int = 0
        self._grid_vertex_count: int = 0
        self._axes_vao: int = 0
        self._axes_vbo: int = 0
        self._axes_vertex_count: int = 0

        self._ref_pixmap: QPixmap | None = None
        self._ref_opacity: float = 0.35
        self._ref_label: str = ""

        self._last_pos = QPoint()
        self._drag_mode: str = ""
        self._gl_ready = False

        self.gl_vendor: str = ""
        self.gl_renderer: str = ""
        self.gl_version: str = ""
        self.last_gl_error: int = 0

        self._overlay = _ViewportOverlayWidget(self)
        self._overlay.setGeometry(self.rect())
        self._overlay.raise_()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._overlay.setGeometry(self.rect())
        self._overlay.raise_()

    # --- Public API ---
    def load_model(self, path: str | Path, frame_camera: bool = False) -> LoadedModel:
        loaded = load_model_file(path)
        was_empty = self._model is None or self._model.is_empty
        self._model = loaded
        self._model_dirty = True
        if frame_camera or was_empty:
            self.frame_model()
        self.model_loaded.emit(loaded.stats)
        self.update()
        return loaded

    def set_model(self, loaded: LoadedModel | None, frame_camera: bool = True) -> None:
        self._model = loaded
        self._model_dirty = True
        self._visible_submesh_names = None
        self._selected_submesh_names.clear()
        self._submesh_transforms.clear()
        self.explode_factor = 0.0
        if loaded and frame_camera and not loaded.is_empty:
            self.frame_model()
        if loaded:
            self.model_loaded.emit(loaded.stats)
        self.update()

    def clear_model(self) -> None:
        self._model = None
        self._compare_model = None
        self._visible_submesh_names = None
        self._selected_submesh_names.clear()
        self._submesh_transforms.clear()
        self.explode_factor = 0.0
        self._model_dirty = True
        self._compare_dirty = True
        self.update()

    @property
    def current_model_path(self) -> str:
        return self._model.path if self._model else ""

    @property
    def submesh_names(self) -> list[str]:
        return [sm.name for sm in self._model.submeshes] if self._model else []

    def set_submesh_visibility(self, visible_names: set[str] | None) -> None:
        """Restrict rendered submeshes to `visible_names` (`None` = show all)."""
        self._visible_submesh_names = None if visible_names is None else set(visible_names)
        self.update()

    def set_selected_submeshes(self, selected_names: set[str] | None) -> None:
        """Highlight specific submeshes by GLB node name."""
        self._selected_submesh_names = set(selected_names) if selected_names else set()
        self.update()

    def set_submesh_transforms(self, transforms: dict[str, np.ndarray] | None) -> None:
        """Set per-submesh 4x4 float32 row-major model matrices (glTF Y-up) for live previews."""
        self._submesh_transforms = (
            {k: np.asarray(v, dtype=np.float32) for k, v in transforms.items()}
            if transforms
            else {}
        )
        self.update()

    def set_explode_factor(self, factor: float) -> None:
        """Set live GPU exploded-assembly preview factor in [0.0, 1.0]."""
        self.explode_factor = max(0.0, min(1.0, float(factor)))
        self.update()

    def set_show_pivots(self, show: bool) -> None:
        self.show_pivots = bool(show)
        self._highlight_dirty = True
        self.update()

    def set_pivot_socket_overlays(self, pivots: list[dict[str, object]] | None) -> None:
        """Build RGB axis crosshairs + ring gizmos for pivots & sockets (glTF Y-up positions)."""
        if not pivots:
            self._pivot_gizmo_lines = None
            self._highlight_dirty = True
            self.update()
            return
        verts: list[tuple[float, float, float, float, float, float, float]] = []
        for pv in pivots:
            pos = pv.get("position")
            if not isinstance(pos, (list, tuple)) or len(pos) < 3:
                continue
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            s = float(pv.get("size", 0.08))  # type: ignore[arg-type]
            # Local axes
            verts.extend([
                (px, py, pz, 0.95, 0.28, 0.28, 0.98), (px + s, py, pz, 0.95, 0.28, 0.28, 0.98),
                (px, py, pz, 0.28, 0.92, 0.42, 0.98), (px, py + s, pz, 0.28, 0.92, 0.42, 0.98),
                (px, py, pz, 0.30, 0.58, 0.98, 0.98), (px, py, pz + s, 0.30, 0.58, 0.98, 0.98),
            ])
            # Optional rotation/slide axis highlight in amber
            ax = pv.get("axis")
            if isinstance(ax, (list, tuple)) and len(ax) >= 3:
                vec = np.array([float(ax[0]), float(ax[1]), float(ax[2])], dtype=np.float32)
                ln = float(np.linalg.norm(vec))
                if ln > 1e-5:
                    vec = vec / ln * (s * 1.9)
                    verts.extend([
                        (px - float(vec[0]), py - float(vec[1]), pz - float(vec[2]), 0.98, 0.78, 0.16, 0.98),
                        (px + float(vec[0]), py + float(vec[1]), pz + float(vec[2]), 0.98, 0.78, 0.16, 0.98),
                    ])
        self._pivot_gizmo_lines = np.asarray(verts, dtype=np.float32) if verts else None
        self._highlight_dirty = True
        self.update()

    def visible_and_selected_stats(self) -> dict[str, int]:
        """Return exact vertex/triangle/part counts for visible & selected submeshes vs total."""
        if self._model is None or self._model.is_empty:
            return {
                "visible_verts": 0, "visible_tris": 0, "visible_parts": 0,
                "selected_verts": 0, "selected_tris": 0, "selected_parts": 0,
                "total_verts": 0, "total_tris": 0, "total_parts": 0,
                "unique_tris": 0,
            }
        vv = vt = vp = sv = st = sp = tv = tt = 0
        for sm in self._model.submeshes:
            tv += sm.vertex_count
            tt += sm.face_count
            is_vis = (self._visible_submesh_names is None) or (sm.name in self._visible_submesh_names)
            if is_vis:
                vv += sm.vertex_count
                vt += sm.face_count
                vp += 1
            if sm.name in self._selected_submesh_names:
                sv += sm.vertex_count
                st += sm.face_count
                sp += 1
        return {
            "visible_verts": vv, "visible_tris": vt, "visible_parts": vp,
            "selected_verts": sv, "selected_tris": st, "selected_parts": sp,
            "total_verts": tv, "total_tris": tt, "total_parts": len(self._model.submeshes),
            "unique_tris": self._model.stats.unique_triangle_count or tt,
        }

    def _effective_submesh_model_matrix(self, sm_name: str, sm_centroid: list[float]) -> np.ndarray:
        """Compute 4x4 row-major float32 model matrix combining custom transform & explode offset."""
        base = self._submesh_transforms.get(sm_name)
        mat = base.copy() if base is not None else np.eye(4, dtype=np.float32)
        if self.explode_factor > 1e-4 and self._model and len(self._model.submeshes) > 1:
            bmin = np.asarray(self._model.stats.bounds_min, dtype=np.float32)
            bmax = np.asarray(self._model.stats.bounds_max, dtype=np.float32)
            center = 0.5 * (bmin + bmax)
            diag = max(float(np.linalg.norm(bmax - bmin)), 0.1)
            c = np.asarray(sm_centroid, dtype=np.float32)
            delta = c - center
            ln = float(np.linalg.norm(delta))
            if ln > 1e-5:
                offset = (delta / ln) * (self.explode_factor * diag * 0.42)
                mat[0, 3] += offset[0]
                mat[1, 3] += offset[1]
                mat[2, 3] += offset[2]
        return mat

    def frame_submeshes(self, names: set[str]) -> None:
        if not self._model or not names:
            return
        pts_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float32)
        pts_max = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float32)
        found = False
        for sm in self._model.submeshes:
            if sm.name in names:
                pts_min = np.minimum(pts_min, np.asarray(sm.bounds_min, dtype=np.float32))
                pts_max = np.maximum(pts_max, np.asarray(sm.bounds_max, dtype=np.float32))
                found = True
        if found and np.isfinite(pts_min).all():
            self.camera.frame_bounds(pts_min.tolist(), pts_max.tolist())
            self.update()

    def load_compare_model(self, path: str | Path | None) -> None:
        self._compare_model = None if path is None else load_model_file(path)
        self._compare_dirty = True
        self.update()

    def load_model_async(
        self,
        path: str | Path,
        frame_camera: bool = False,
        on_loaded: Callable[[LoadedModel], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> int:
        """Load a mesh off the GUI thread and queue VBO upload on the next paintGL tick."""
        target = Path(path)
        self._async_req_id += 1
        req_id = self._async_req_id
        self._main_callbacks[req_id] = (frame_camera, on_loaded, on_error)
        loader = _MeshLoadThread(req_id, target, parent=self)
        loader.completed.connect(self._on_async_main_loaded)
        loader.finished.connect(lambda l=loader: self._retire_loader(l))
        self._active_loaders.append(loader)
        loader.start()
        return req_id

    def load_compare_model_async(
        self,
        path: str | Path | None,
        on_loaded: Callable[[LoadedModel], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> int:
        self._async_cmp_req_id += 1
        req_id = self._async_cmp_req_id
        if path is None:
            self._compare_model = None
            self._compare_dirty = True
            self.update()
            return req_id
        self._cmp_callbacks[req_id] = (on_loaded, on_error)
        loader = _MeshLoadThread(req_id, Path(path), parent=self)
        loader.completed.connect(self._on_async_compare_loaded)
        loader.finished.connect(lambda l=loader: self._retire_loader(l))
        self._active_loaders.append(loader)
        loader.start()
        return req_id

    def _retire_loader(self, loader: _MeshLoadThread) -> None:
        if loader in self._active_loaders:
            self._active_loaders.remove(loader)
        loader.deleteLater()

    def _on_async_main_loaded(self, req_id: int, loaded: LoadedModel | None, error: str) -> None:
        frame_cam, on_ok, on_err = self._main_callbacks.pop(req_id, (False, None, None))
        if req_id != self._async_req_id:
            return  # Superseded by a newer request
        if error or loaded is None:
            if on_err:
                on_err(error or "Failed to load mesh.")
            return
        was_empty = self._model is None or self._model.is_empty
        self.set_model(loaded, frame_camera=(frame_cam or was_empty))
        if on_ok:
            on_ok(loaded)

    def _on_async_compare_loaded(self, req_id: int, loaded: LoadedModel | None, error: str) -> None:
        on_ok, on_err = self._cmp_callbacks.pop(req_id, (None, None))
        if req_id != self._async_cmp_req_id:
            return
        if error or loaded is None:
            if on_err:
                on_err(error or "Failed to load compare mesh.")
            return
        self._compare_model = loaded
        self._compare_dirty = True
        self.update()
        if on_ok:
            on_ok(loaded)

    def shutdown_async_loaders(self, timeout_ms: int = 2000) -> None:
        for loader in list(self._active_loaders):
            if loader.isRunning():
                loader.wait(timeout_ms)
        self._active_loaders.clear()

    def set_compare_mode(self, mode: CompareMode) -> None:
        self.compare_mode = mode
        self.update()

    def set_compare_wipe_ratio(self, ratio: float) -> None:
        self.compare_wipe_ratio = max(0.05, min(0.95, float(ratio)))
        self.update()

    def set_compare_labels(self, before_label: str, after_label: str) -> None:
        self._compare_before_label = before_label
        self._compare_after_label = after_label
        self.update()

    def set_region_overlays(
        self,
        *,
        target_boxes: list[tuple[list[float], list[float]]] | None = None,
        protected_boxes: list[tuple[list[float], list[float]]] | None = None,
        defect_boxes: list[tuple[list[float], list[float]]] | None = None,
    ) -> None:
        if target_boxes is not None:
            self._target_boxes = list(target_boxes)
        if protected_boxes is not None:
            self._protected_boxes = list(protected_boxes)
        if defect_boxes is not None:
            self._defect_boxes = list(defect_boxes)
        self._highlight_dirty = True
        self.update()

    def set_overlay_visibility(
        self,
        *,
        show_target: bool | None = None,
        show_protected: bool | None = None,
        show_defects: bool | None = None,
    ) -> None:
        if show_target is not None:
            self.show_target_overlay = bool(show_target)
        if show_protected is not None:
            self.show_protected_overlay = bool(show_protected)
        if show_defects is not None:
            self.show_defect_overlays = bool(show_defects)
        self._highlight_dirty = True
        self.update()

    def set_component_gizmo_overlays(self, lines_rgba: np.ndarray | None) -> None:
        """Set arbitrary GL_LINES gizmo geometry (N, 7) float32 [x,y,z,r,g,b,a] in glTF Y-up."""
        if lines_rgba is None or len(lines_rgba) == 0:
            self._component_gizmo_lines = None
        else:
            arr = np.asarray(lines_rgba, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 7:
                self._component_gizmo_lines = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                self._component_gizmo_lines = None
        self._highlight_dirty = True
        self.update()

    def set_pick_mode(self, enabled: bool) -> None:
        """Toggle click-to-pick 3D surface points on the active mesh."""
        self.pick_mode = bool(enabled)
        if self.pick_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()
        self.update()

    def _pick_surface_hit_at(self, pos: QPoint) -> tuple[str, list[float]] | None:
        """Fast vectorized NumPy Möller–Trumbore ray-triangle hit returning (submesh_name, [x,y,z])."""
        if self._model is None or self._model.is_empty:
            return None
        w = max(1, self.width())
        h = max(1, self.height())
        ndc_x = (2.0 * float(pos.x()) / float(w)) - 1.0
        ndc_y = 1.0 - (2.0 * float(pos.y()) / float(h))

        aspect = float(w) / float(h)
        vp_mat = self.camera.projection_matrix(aspect) @ self.camera.view_matrix()
        try:
            inv_vp = np.linalg.inv(vp_mat.astype(np.float64))
        except np.linalg.LinAlgError:
            return None

        p_near = inv_vp @ np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64)
        p_far = inv_vp @ np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)
        if abs(p_near[3]) < 1e-9 or abs(p_far[3]) < 1e-9:
            return None
        orig = p_near[:3] / p_near[3]
        far_pt = p_far[:3] / p_far[3]
        rd = far_pt - orig
        rd_len = float(np.linalg.norm(rd))
        if rd_len < 1e-9:
            return None
        rd = rd / rd_len

        best_t = float("inf")
        best_hit: np.ndarray | None = None
        best_name = ""
        eps = 1e-7
        for sm in self._model.submeshes:
            if self._visible_submesh_names is not None and sm.name not in self._visible_submesh_names:
                continue
            pts = sm.positions
            if pts.size < 9:
                continue
            m_mat = self._effective_submesh_model_matrix(sm.name, sm.centroid).astype(np.float64)
            is_id = np.allclose(m_mat, np.eye(4))
            world_pts = pts if is_id else (pts.astype(np.float64) @ m_mat[:3, :3].T + m_mat[:3, 3])
            tris = world_pts.reshape(-1, 3, 3)
            smin = world_pts.min(axis=0).astype(np.float64)
            smax = world_pts.max(axis=0).astype(np.float64)
            inv_d = np.where(np.abs(rd) > 1e-12, 1.0 / np.where(np.abs(rd) > 1e-12, rd, 1.0), 1e18)
            t1 = (smin - orig) * inv_d
            t2 = (smax - orig) * inv_d
            tmin = float(np.max(np.minimum(t1, t2)))
            tmax = float(np.min(np.maximum(t1, t2)))
            if tmax < 0.0 or tmin > tmax or tmin > best_t:
                continue

            v0 = tris[:, 0, :].astype(np.float64)
            e1 = tris[:, 1, :].astype(np.float64) - v0
            e2 = tris[:, 2, :].astype(np.float64) - v0
            pvec = np.cross(rd, e2)
            det = np.einsum("ij,ij->i", e1, pvec)
            valid = np.abs(det) > eps
            if not np.any(valid):
                continue
            inv_det = np.zeros_like(det)
            inv_det[valid] = 1.0 / det[valid]
            tvec = orig - v0
            u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
            valid &= (u >= 0.0) & (u <= 1.0)
            if not np.any(valid):
                continue
            qvec = np.cross(tvec, e1)
            v = np.einsum("ij,ij->i", rd[None, :], qvec) * inv_det
            valid &= (v >= 0.0) & (u + v <= 1.0)
            if not np.any(valid):
                continue
            t = np.einsum("ij,ij->i", e2, qvec) * inv_det
            valid &= (t > eps) & (t < best_t)
            if np.any(valid):
                cand_t = float(np.min(t[valid]))
                if cand_t < best_t:
                    best_t = cand_t
                    best_hit = orig + rd * best_t
                    best_name = sm.name

        if best_hit is None:
            return None
        return best_name, [round(float(best_hit[0]), 5), round(float(best_hit[1]), 5), round(float(best_hit[2]), 5)]

    def _pick_surface_point_at(self, pos: QPoint) -> list[float] | None:
        hit = self._pick_surface_hit_at(pos)
        return hit[1] if hit is not None else None

    def set_shading_mode(self, mode: ShadingMode) -> None:
        self.shading_mode = mode
        self.update()

    def set_lighting_preset(self, preset: LightingPreset) -> None:
        self.lighting_preset = preset
        self.update()

    def set_exposure(self, exposure: float) -> None:
        self.exposure = max(0.3, min(2.8, float(exposure)))
        self.update()

    def set_grid_options(
        self,
        *,
        show_grid: bool | None = None,
        show_axes: bool | None = None,
        grid_below_asset: bool | None = None,
        grid_opacity: float | None = None,
    ) -> None:
        if show_grid is not None:
            self.show_grid = bool(show_grid)
        if show_axes is not None:
            self.show_axes = bool(show_axes)
        if grid_below_asset is not None:
            self.grid_below_asset = bool(grid_below_asset)
        if grid_opacity is not None:
            self.grid_opacity = max(0.0, min(1.0, float(grid_opacity)))
        self.update()

    def set_highlight_bounds(self, bounds: tuple[list[float], list[float]] | None) -> None:
        self._highlight_bounds = bounds
        self._highlight_dirty = True
        self.update()

    def focus_bounds(self, bmin: list[float], bmax: list[float]) -> None:
        self.camera.frame_bounds(bmin, bmax)
        self.set_highlight_bounds((list(bmin), list(bmax)))
        self.update()

    def set_orthographic(self, ortho: bool) -> None:
        self.camera.orthographic = ortho
        self.update()

    def set_view_preset(self, preset: str) -> None:
        self.camera.set_preset(preset)
        self.update()

    def frame_model(self) -> None:
        if self._model and not self._model.is_empty:
            self.camera.frame_bounds(self._model.stats.bounds_min, self._model.stats.bounds_max)
        else:
            self.camera.target = np.array([0.0, 0.15, 0.0], dtype=np.float32)
            self.camera.distance = 1.2
        self.update()

    def set_reference_overlay(self, image_path: str | Path | None, opacity: float = 0.35, label: str = "") -> None:
        if image_path is None:
            self._ref_pixmap = None
            self._ref_label = ""
        else:
            pm = QPixmap(str(image_path))
            self._ref_pixmap = pm if not pm.isNull() else None
            self._ref_label = label
        self._ref_opacity = max(0.0, min(1.0, opacity))
        self.update()

    def set_reference_opacity(self, opacity: float) -> None:
        self._ref_opacity = max(0.0, min(1.0, opacity))
        self.update()

    @property
    def current_stats(self) -> MeshStats | None:
        return self._model.stats if self._model else None

    @property
    def gl_ready(self) -> bool:
        return self._gl_ready

    # --- OpenGL Resource Management ---
    def _delete_gpu_model(self, gpu_model: _GpuModel | None) -> None:
        if gpu_model is None:
            return
        for sm in gpu_model.submeshes:
            try:
                for buf in (sm.vbo_pos, sm.vbo_norm, sm.vbo_uv, sm.vbo_tan):
                    if buf:
                        GL.glDeleteBuffers(1, [buf])
                if sm.vao:
                    GL.glDeleteVertexArrays(1, [sm.vao])
            except Exception:
                pass
        if gpu_model.owned_textures:
            try:
                GL.glDeleteTextures(len(gpu_model.owned_textures), gpu_model.owned_textures)
            except Exception:
                pass

    def _upload_texture_2d(self, arr: np.ndarray | None, tex_cache: dict[int, int], owned: list[int]) -> int:
        if arr is None or arr.ndim != 3:
            return 0
        key = id(arr)
        if key in tex_cache:
            return tex_cache[key]
        h, w, c = arr.shape
        if c == 4:
            fmt = GL.GL_RGBA
        elif c == 3:
            fmt = GL.GL_RGB
        else:
            return 0
        data = np.ascontiguousarray(arr, dtype=np.uint8)
        tid = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, fmt, w, h, 0, fmt, GL.GL_UNSIGNED_BYTE, data)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        tex_cache[key] = tid
        owned.append(tid)
        return tid

    def _upload_model(self, model: LoadedModel | None) -> _GpuModel | None:
        if model is None or model.is_empty:
            return None
        gpu_submeshes: list[_GpuSubMesh] = []
        tex_cache: dict[int, int] = {}
        owned_tex: list[int] = []
        alpha_mode_map = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}
        for sm in model.submeshes:
            pos = np.ascontiguousarray(sm.positions, dtype=np.float32)
            norm = np.ascontiguousarray(sm.normals, dtype=np.float32)
            if pos.size == 0 or norm.size == 0:
                continue
            n_v = int(pos.shape[0])
            uv = (
                np.ascontiguousarray(sm.texcoords, dtype=np.float32)
                if sm.texcoords is not None and sm.texcoords.shape == (n_v, 2)
                else np.zeros((n_v, 2), dtype=np.float32)
            )
            tan = (
                np.ascontiguousarray(sm.tangents, dtype=np.float32)
                if sm.tangents is not None and sm.tangents.shape == (n_v, 4)
                else np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n_v, 1))
            )

            vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(vao)

            vbo_pos = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_pos)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            vbo_norm = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_norm)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, norm.nbytes, norm, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            vbo_uv = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_uv)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, uv.nbytes, uv, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(2)
            GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            vbo_tan = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_tan)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, tan.nbytes, tan, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(3)
            GL.glVertexAttribPointer(3, 4, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindVertexArray(0)

            tex_b = self._upload_texture_2d(sm.base_color_image, tex_cache, owned_tex)
            tex_n = self._upload_texture_2d(sm.normal_image, tex_cache, owned_tex)
            tex_o = self._upload_texture_2d(sm.orm_image, tex_cache, owned_tex)
            tex_e = self._upload_texture_2d(sm.emissive_image, tex_cache, owned_tex)

            gpu_submeshes.append(
                _GpuSubMesh(
                    name=sm.name,
                    vao=vao,
                    vbo_pos=vbo_pos,
                    vbo_norm=vbo_norm,
                    vbo_uv=vbo_uv,
                    vbo_tan=vbo_tan,
                    vertex_count=n_v,
                    face_count=sm.face_count,
                    raw_vertex_count=sm.vertex_count,
                    color_rgba=sm.color_rgba,
                    metallic=sm.metallic,
                    roughness=sm.roughness,
                    normal_scale=sm.normal_scale,
                    emissive_factor=sm.emissive_factor,
                    alpha_mode=alpha_mode_map.get(sm.alpha_mode.upper(), 0),
                    alpha_cutoff=sm.alpha_cutoff,
                    tex_base=tex_b,
                    tex_normal=tex_n,
                    tex_orm=tex_o,
                    tex_emissive=tex_e,
                    has_ao=bool(sm.has_ao_map and tex_o),
                    has_mr=bool(sm.has_mr_map and tex_o),
                    bounds_min=list(sm.bounds_min),
                    bounds_max=list(sm.bounds_max),
                    centroid=list(sm.centroid),
                    material_name=sm.material_name,
                )
            )
        return _GpuModel(submeshes=gpu_submeshes, owned_textures=owned_tex)

    def _cleanup_gl(self) -> None:
        if not self._gl_ready:
            return
        ctx = self.context()
        if ctx is None or not ctx.isValid():
            return
        self.makeCurrent()
        try:
            self._delete_gpu_model(self._gpu_model)
            self._delete_gpu_model(self._gpu_compare)
            self._gpu_model = None
            self._gpu_compare = None
            if self._grid_vbo:
                GL.glDeleteBuffers(1, [self._grid_vbo])
                self._grid_vbo = 0
            if self._grid_vao:
                GL.glDeleteVertexArrays(1, [self._grid_vao])
                self._grid_vao = 0
            if self._axes_vbo:
                GL.glDeleteBuffers(1, [self._axes_vbo])
                self._axes_vbo = 0
            if self._axes_vao:
                GL.glDeleteVertexArrays(1, [self._axes_vao])
                self._axes_vao = 0
            if self._highlight_vbo:
                GL.glDeleteBuffers(1, [self._highlight_vbo])
                self._highlight_vbo = 0
            if self._highlight_vao:
                GL.glDeleteVertexArrays(1, [self._highlight_vao])
                self._highlight_vao = 0
            self._line_prog = None
            self._mesh_prog = None
            self._gl_ready = False
        finally:
            self.doneCurrent()

    # --- OpenGL Lifecycle ---
    def initializeGL(self) -> None:
        ctx = self.context()
        if ctx is not None:
            ctx.aboutToBeDestroyed.connect(self._cleanup_gl)

        raw_vendor = GL.glGetString(GL.GL_VENDOR)
        raw_renderer = GL.glGetString(GL.GL_RENDERER)
        raw_version = GL.glGetString(GL.GL_VERSION)
        self.gl_vendor = raw_vendor.decode("utf-8", errors="replace") if raw_vendor else ""
        self.gl_renderer = raw_renderer.decode("utf-8", errors="replace") if raw_renderer else ""
        self.gl_version = raw_version.decode("utf-8", errors="replace") if raw_version else ""
        logger.info("Viewport OpenGL initialized: %s | %s | %s", self.gl_vendor, self.gl_renderer, self.gl_version)

        self._line_prog = _compile_program(_LINE_VERT_SRC, _LINE_FRAG_SRC, "GridLineShader")
        self._mesh_prog = _compile_program(_MESH_VERT_SRC, _MESH_FRAG_SRC, "StudioMeshShader")

        # Build static studio ground grid and axes as separate VAOs/VBOs
        stride = 7 * 4  # 3 pos + 4 color float32

        def _make_line_vao(arr: np.ndarray) -> tuple[int, int, int]:
            vao = int(GL.glGenVertexArrays(1))
            vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindVertexArray(0)
            return vao, vbo, int(arr.shape[0])

        self._grid_vao, self._grid_vbo, self._grid_vertex_count = _make_line_vao(_build_grid_data())
        self._axes_vao, self._axes_vbo, self._axes_vertex_count = _make_line_vao(_build_axes_data())

        self._model_dirty = self._model is not None
        self._compare_dirty = self._compare_model is not None
        self._gl_ready = True
        self.last_gl_error = int(GL.glGetError())

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_ready:
            return
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _compute_mvp(self, vw: int, vh: int, model_y_offset: float = 0.0, model_scale: float = 1.0) -> np.ndarray:
        aspect = float(vw) / max(1.0, float(vh))
        proj = self.camera.projection_matrix(aspect)
        view = self.camera.view_matrix()
        if model_y_offset != 0.0 or model_scale != 1.0:
            model = np.eye(4, dtype=np.float32)
            model[0, 0] = model_scale
            model[2, 2] = model_scale
            model[1, 3] = model_y_offset
            mat = proj @ view @ model
        else:
            mat = proj @ view
        # Column-major for OpenGL GL_FALSE upload
        return np.ascontiguousarray(mat.T, dtype=np.float32)

    def _draw_grid_and_axes(self, vw: int, vh: int) -> None:
        if self._line_prog is None:
            return
        if not self.show_grid and not self.show_axes:
            return

        y_off = 0.0
        g_scale = 1.0
        if self._model and not self._model.is_empty:
            if self.grid_below_asset:
                y_off = float(self._model.stats.bounds_min[1]) - 0.002
            dims = self._model.stats.dimensions
            if len(dims) == 3:
                g_scale = max(0.5, min(6.0, max(dims[0], dims[2]) * 1.15))

        mvp_grid = self._compute_mvp(vw, vh, model_y_offset=y_off, model_scale=g_scale)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glLineWidth(1.0)
        self._line_prog.bind()
        loc_mvp = self._line_prog.uniformLocation("u_mvp")
        loc_op = self._line_prog.uniformLocation("u_opacity")
        GL.glUniformMatrix4fv(loc_mvp, 1, GL.GL_FALSE, mvp_grid)
        if self.show_grid and self._grid_vao:
            GL.glUniform1f(loc_op, float(self.grid_opacity))
            GL.glBindVertexArray(self._grid_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, self._grid_vertex_count)
        if self.show_axes and self._axes_vao:
            GL.glUniform1f(loc_op, 1.0)
            GL.glBindVertexArray(self._axes_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, self._axes_vertex_count)
        GL.glBindVertexArray(0)
        self._line_prog.release()
        GL.glDisable(GL.GL_BLEND)

    def _draw_highlight_box(self, mvp_col_major: np.ndarray) -> None:
        if self._line_prog is None or self._highlight_vao == 0 or self._highlight_vertex_count == 0:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glLineWidth(1.0)
        self._line_prog.bind()
        GL.glUniformMatrix4fv(self._line_prog.uniformLocation("u_mvp"), 1, GL.GL_FALSE, mvp_col_major)
        GL.glUniform1f(self._line_prog.uniformLocation("u_opacity"), 1.0)
        GL.glBindVertexArray(self._highlight_vao)
        GL.glDrawArrays(GL.GL_LINES, 0, self._highlight_vertex_count)
        GL.glBindVertexArray(0)
        self._line_prog.release()
        GL.glLineWidth(1.0)
        GL.glDisable(GL.GL_BLEND)

    def _draw_gpu_model(self, gpu_model: _GpuModel | None, vp_col_major: np.ndarray, mode: ShadingMode, ghost: bool = False) -> None:
        if gpu_model is None or not gpu_model.submeshes or self._mesh_prog is None:
            return

        cam_pos = self.camera.eye_position()
        self._mesh_prog.bind()
        loc_vp = self._mesh_prog.uniformLocation("u_vp")
        loc_model = self._mesh_prog.uniformLocation("u_model")
        loc_nmat = self._mesh_prog.uniformLocation("u_normal_mat")
        loc_cam = self._mesh_prog.uniformLocation("u_cam_pos")
        loc_col = self._mesh_prog.uniformLocation("u_base_color")
        loc_met = self._mesh_prog.uniformLocation("u_metallic")
        loc_rgh = self._mesh_prog.uniformLocation("u_roughness")
        loc_ns = self._mesh_prog.uniformLocation("u_normal_scale")
        loc_emf = self._mesh_prog.uniformLocation("u_emissive_factor")
        loc_hb = self._mesh_prog.uniformLocation("u_has_base_tex")
        loc_hn = self._mesh_prog.uniformLocation("u_has_normal_tex")
        loc_hmr = self._mesh_prog.uniformLocation("u_has_mr_tex")
        loc_hao = self._mesh_prog.uniformLocation("u_has_ao_tex")
        loc_hem = self._mesh_prog.uniformLocation("u_has_emissive_tex")
        loc_sel = self._mesh_prog.uniformLocation("u_selected_highlight")
        loc_mod = self._mesh_prog.uniformLocation("u_mode")
        loc_preset = self._mesh_prog.uniformLocation("u_lighting_preset")
        loc_exp = self._mesh_prog.uniformLocation("u_exposure")
        loc_amode = self._mesh_prog.uniformLocation("u_alpha_mode")
        loc_acut = self._mesh_prog.uniformLocation("u_alpha_cutoff")

        GL.glUniformMatrix4fv(loc_vp, 1, GL.GL_FALSE, vp_col_major)
        GL.glUniform3f(loc_cam, float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        GL.glUniform1i(loc_preset, LIGHTING_PRESET_IDS.get(self.lighting_preset, 0))
        GL.glUniform1f(loc_exp, float(self.exposure))
        GL.glUniform1i(self._mesh_prog.uniformLocation("u_base_tex"), 0)
        GL.glUniform1i(self._mesh_prog.uniformLocation("u_normal_tex"), 1)
        GL.glUniform1i(self._mesh_prog.uniformLocation("u_orm_tex"), 2)
        GL.glUniform1i(self._mesh_prog.uniformLocation("u_emissive_tex"), 3)

        def _upload_xform(sm: _GpuSubMesh, use_explode: bool) -> None:
            m = self._effective_submesh_model_matrix(sm.name, sm.centroid) if use_explode else np.eye(4, dtype=np.float32)
            GL.glUniformMatrix4fv(loc_model, 1, GL.GL_FALSE, np.ascontiguousarray(m.T, dtype=np.float32))
            nm3 = np.ascontiguousarray(m[:3, :3].T, dtype=np.float32)
            GL.glUniformMatrix3fv(loc_nmat, 1, GL.GL_FALSE, nm3)

        is_main = gpu_model is self._gpu_model
        visible_set = self._visible_submesh_names if is_main else None

        if ghost:
            GL.glEnable(GL.GL_BLEND)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glUniform1i(loc_mod, 2)
            GL.glUniform4f(loc_col, 0.92, 0.64, 0.26, 0.45)
            for sm in gpu_model.submeshes:
                _upload_xform(sm, False)
                GL.glBindVertexArray(sm.vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)
            GL.glBindVertexArray(0)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glDisable(GL.GL_BLEND)
            self._mesh_prog.release()
            return

        if mode == "wireframe":
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glUniform1i(loc_mod, 2)
            for sm in gpu_model.submeshes:
                if visible_set is not None and sm.name not in visible_set:
                    continue
                is_sel = is_main and (sm.name in self._selected_submesh_names)
                if is_sel:
                    GL.glUniform4f(loc_col, 0.98, 0.72, 0.18, 0.98)
                else:
                    GL.glUniform4f(loc_col, 0.25, 0.72, 0.63, 0.95)
                _upload_xform(sm, is_main)
                GL.glBindVertexArray(sm.vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)
            GL.glBindVertexArray(0)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            self._mesh_prog.release()
            return

        if mode == "normals":
            shader_mode = 3
        elif mode == "curvature":
            shader_mode = 4
        elif mode == "solid":
            shader_mode = 0
        elif mode == "clay":
            shader_mode = 5
        else:
            shader_mode = 1
        GL.glUniform1i(loc_mod, shader_mode)

        opaque: list[_GpuSubMesh] = []
        translucent: list[_GpuSubMesh] = []
        for sm in gpu_model.submeshes:
            if visible_set is not None and sm.name not in visible_set:
                continue
            if mode == "material" and (sm.alpha_mode == 2 or sm.color_rgba[3] < 0.96):
                translucent.append(sm)
            else:
                opaque.append(sm)

        def _bind_and_draw(sm: _GpuSubMesh, blend_alpha: bool) -> None:
            r, g, b, a = sm.color_rgba
            if blend_alpha:
                a = max(0.18, min(0.85, a))
            _upload_xform(sm, is_main)
            GL.glUniform4f(loc_col, r, g, b, a)
            GL.glUniform1f(loc_met, sm.metallic)
            GL.glUniform1f(loc_rgh, sm.roughness)
            GL.glUniform1f(loc_ns, sm.normal_scale)
            GL.glUniform3f(loc_emf, sm.emissive_factor[0], sm.emissive_factor[1], sm.emissive_factor[2])
            GL.glUniform1i(loc_amode, sm.alpha_mode)
            GL.glUniform1f(loc_acut, sm.alpha_cutoff)
            GL.glUniform1i(loc_hb, 1 if sm.tex_base else 0)
            GL.glUniform1i(loc_hn, 1 if sm.tex_normal else 0)
            GL.glUniform1i(loc_hmr, 1 if sm.has_mr else 0)
            GL.glUniform1i(loc_hao, 1 if sm.has_ao else 0)
            GL.glUniform1i(loc_hem, 1 if sm.tex_emissive else 0)
            is_sel = is_main and (sm.name in self._selected_submesh_names) and (visible_set is None or len(visible_set) > 1)
            GL.glUniform1f(loc_sel, 0.72 if is_sel else 0.0)

            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sm.tex_base)
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sm.tex_normal)
            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sm.tex_orm)
            GL.glActiveTexture(GL.GL_TEXTURE3)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sm.tex_emissive)
            GL.glBindVertexArray(sm.vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)

        # Pass 1: opaque geometry
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        for sm in opaque:
            _bind_and_draw(sm, False)

        # Pass 2: translucent glass / liquid
        if translucent:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            for sm in translucent:
                _bind_and_draw(sm, True)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        for unit in (GL.GL_TEXTURE3, GL.GL_TEXTURE2, GL.GL_TEXTURE1, GL.GL_TEXTURE0):
            GL.glActiveTexture(unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glBindVertexArray(0)
        self._mesh_prog.release()

    def paintGL(self) -> None:
        if not self._gl_ready:
            return

        # Lazy GPU uploads inside paintGL where context is guaranteed current
        if self._model_dirty:
            with log_stage(logger, "gl_vbo_upload", f"main verts={self._model.stats.vertex_count if self._model else 0}"):
                self._delete_gpu_model(self._gpu_model)
                self._gpu_model = self._upload_model(self._model)
                self._model_dirty = False
        if self._compare_dirty:
            with log_stage(logger, "gl_vbo_upload", f"compare verts={self._compare_model.stats.vertex_count if self._compare_model else 0}"):
                self._delete_gpu_model(self._gpu_compare)
                self._gpu_compare = self._upload_model(self._compare_model)
                self._compare_dirty = False
        if self._highlight_dirty:
            if self._highlight_vbo:
                GL.glDeleteBuffers(1, [self._highlight_vbo])
                self._highlight_vbo = 0
            if self._highlight_vao:
                GL.glDeleteVertexArrays(1, [self._highlight_vao])
                self._highlight_vao = 0
            self._highlight_vertex_count = 0
            chunks: list[np.ndarray] = []
            if self._highlight_bounds is not None:
                bmin, bmax = self._highlight_bounds
                chunks.append(_build_bbox_lines(bmin, bmax, (0.98, 0.72, 0.18, 0.96)))
            if self.show_target_overlay:
                for bmin, bmax in self._target_boxes:
                    chunks.append(_build_bbox_lines(bmin, bmax, (0.21, 0.72, 0.65, 0.95)))
            if self.show_protected_overlay:
                for bmin, bmax in self._protected_boxes:
                    chunks.append(_build_bbox_lines(bmin, bmax, (0.34, 0.56, 0.95, 0.92)))
            if self.show_defect_overlays:
                for bmin, bmax in self._defect_boxes:
                    chunks.append(_build_bbox_lines(bmin, bmax, (0.92, 0.34, 0.28, 0.88)))
            if self._component_gizmo_lines is not None and len(self._component_gizmo_lines) > 0:
                chunks.append(self._component_gizmo_lines)
            if self.show_pivots and self._pivot_gizmo_lines is not None and len(self._pivot_gizmo_lines) > 0:
                chunks.append(self._pivot_gizmo_lines)
            if chunks:
                arr = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
                stride = 7 * 4
                self._highlight_vao = int(GL.glGenVertexArrays(1))
                self._highlight_vbo = int(GL.glGenBuffers(1))
                GL.glBindVertexArray(self._highlight_vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._highlight_vbo)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
                GL.glEnableVertexAttribArray(0)
                GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
                GL.glEnableVertexAttribArray(1)
                GL.glVertexAttribPointer(1, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                GL.glBindVertexArray(0)
                self._highlight_vertex_count = int(arr.shape[0])
            self._highlight_dirty = False

        dpr = self.devicePixelRatioF()
        pw = max(1, int(self.width() * dpr))
        ph = max(1, int(self.height() * dpr))

        GL.glClearColor(0.088, 0.098, 0.112, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        if self.compare_mode == "split" and self._gpu_compare is not None:
            half_w = pw // 2
            GL.glEnable(GL.GL_SCISSOR_TEST)

            # Left half: Before (checkpoint)
            GL.glScissor(0, 0, half_w, ph)
            GL.glViewport(0, 0, half_w, ph)
            mvp_l = self._compute_mvp(half_w, ph)
            self._draw_grid_and_axes(half_w, ph)
            self._draw_gpu_model(self._gpu_compare, mvp_l, self.shading_mode)

            # Right half: After (current)
            GL.glScissor(half_w, 0, pw - half_w, ph)
            GL.glViewport(half_w, 0, pw - half_w, ph)
            mvp_r = self._compute_mvp(pw - half_w, ph)
            self._draw_grid_and_axes(pw - half_w, ph)
            self._draw_gpu_model(self._gpu_model, mvp_r, self.shading_mode)
            GL.glDisable(GL.GL_SCISSOR_TEST)
        elif self.compare_mode == "wipe" and self._gpu_compare is not None:
            wipe_px = max(1, min(pw - 1, int(round(pw * self.compare_wipe_ratio))))
            GL.glViewport(0, 0, pw, ph)
            mvp = self._compute_mvp(pw, ph)
            GL.glEnable(GL.GL_SCISSOR_TEST)

            # Left slice: Before (checkpoint / original)
            GL.glScissor(0, 0, wipe_px, ph)
            self._draw_grid_and_axes(pw, ph)
            self._draw_gpu_model(self._gpu_compare, mvp, self.shading_mode)

            # Right slice: After (current / preview)
            GL.glScissor(wipe_px, 0, pw - wipe_px, ph)
            self._draw_grid_and_axes(pw, ph)
            self._draw_gpu_model(self._gpu_model, mvp, self.shading_mode)
            GL.glDisable(GL.GL_SCISSOR_TEST)
        else:
            GL.glViewport(0, 0, pw, ph)
            mvp = self._compute_mvp(pw, ph)
            self._draw_grid_and_axes(pw, ph)
            self._draw_gpu_model(self._gpu_model, mvp, self.shading_mode)
            if self.compare_mode == "ghost" and self._gpu_compare is not None:
                self._draw_gpu_model(self._gpu_compare, mvp, self.shading_mode, ghost=True)
            if self._highlight_vertex_count > 0:
                self._draw_highlight_box(mvp)

        # Clean GL state (no QPainter inside Core Profile paintGL!)
        GL.glBindVertexArray(0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glUseProgram(0)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_BLEND)
        self.last_gl_error = int(GL.glGetError())
        self._overlay.update()

    # --- Mouse Interaction ---
    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position().toPoint()
        self._press_pos = self._last_pos
        btn = event.button()
        mods = event.modifiers()
        if (
            btn == Qt.MouseButton.LeftButton
            and self.compare_mode == "wipe"
            and self._compare_model is not None
            and abs(self._last_pos.x() - int(round(self.width() * self.compare_wipe_ratio))) <= 12
        ):
            self._drag_mode = "wipe"
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        if btn == Qt.MouseButton.MiddleButton or btn == Qt.MouseButton.RightButton:
            self._drag_mode = "pan"
        elif btn == Qt.MouseButton.LeftButton and (mods & Qt.KeyboardModifier.ShiftModifier):
            self._drag_mode = "pan"
        elif btn == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        else:
            self._drag_mode = ""

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if not self._drag_mode:
            if (
                self.compare_mode == "wipe"
                and self._compare_model is not None
                and abs(pos.x() - int(round(self.width() * self.compare_wipe_ratio))) <= 12
            ):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.unsetCursor()
            return
        if self._drag_mode == "wipe":
            self.set_compare_wipe_ratio(float(pos.x()) / max(1.0, float(self.width())))
            return
        dx = float(pos.x() - self._last_pos.x())
        dy = float(pos.y() - self._last_pos.y())
        self._last_pos = pos
        if self._drag_mode == "orbit":
            self.camera.orbit(dx, dy)
        elif self._drag_mode == "pan":
            self.camera.pan(dx, dy)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        moved = (event.position().toPoint() - self._press_pos).manhattanLength()
        was_orbit = self._drag_mode == "orbit"
        self._drag_mode = ""
        if self.pick_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
            if was_orbit and moved <= 4 and event.button() == Qt.MouseButton.LeftButton:
                hit = self._pick_surface_point_at(event.position().toPoint())
                if hit is not None:
                    self.surface_point_picked.emit(hit)
        else:
            self.unsetCursor()
            if was_orbit and moved <= 4 and event.button() == Qt.MouseButton.LeftButton:
                hit_sm = self._pick_surface_hit_at(event.position().toPoint())
                if hit_sm is not None:
                    self.submesh_clicked.emit(hit_sm[0])

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.frame_model()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        if abs(delta) > 0.0:
            self.camera.zoom(delta)
            self.update()
