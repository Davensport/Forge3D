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

ShadingMode = Literal["solid", "material", "wireframe"]
CompareMode = Literal["none", "ghost", "split"]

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
out vec4 frag_color;

void main() {
    frag_color = v_color;
}
"""

_MESH_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;

uniform mat4 u_mvp;

out vec3 v_world_pos;
out vec3 v_norm;

void main() {
    v_world_pos = a_pos;
    v_norm = a_norm;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_MESH_FRAG_SRC = """#version 330 core
in vec3 v_world_pos;
in vec3 v_norm;

uniform vec3 u_cam_pos;
uniform vec4 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform int u_mode; // 0 = solid clay, 1 = material preview, 2 = flat wireframe/ghost

out vec4 frag_color;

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
    vec3 V = normalize(u_cam_pos - v_world_pos);

    vec3 base_rgb = (u_mode == 0) ? vec3(0.68, 0.71, 0.74) : u_base_color.rgb;
    float alpha = (u_mode == 0) ? 1.0 : u_base_color.a;
    float metallic = (u_mode == 0) ? 0.05 : clamp(u_metallic, 0.0, 1.0);
    float roughness = (u_mode == 0) ? 0.55 : clamp(u_roughness, 0.05, 1.0);

    // 3-point studio lighting: warm key, cool fill, subtle teal rim
    vec3 L0 = normalize(vec3(3.0, 4.5, 4.0));
    vec3 L1 = normalize(vec3(-3.5, 2.0, 1.5));
    vec3 L2 = normalize(vec3(0.5, 3.0, -4.5));

    vec3 key_col = vec3(0.95, 0.94, 0.91);
    vec3 fill_col = vec3(0.32, 0.40, 0.48);
    vec3 rim_col = vec3(0.28, 0.54, 0.50);

    float ndl0 = max(dot(N, L0), 0.0);
    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);

    vec3 ambient = base_rgb * 0.24;
    vec3 diffuse = base_rgb * (1.0 - metallic * 0.72) * (key_col * ndl0 * 0.85 + fill_col * ndl1 * 0.55 + rim_col * ndl2 * 0.42);

    float shininess = mix(96.0, 8.0, roughness);
    vec3 spec_tint = mix(vec3(0.45), base_rgb, metallic);
    float spec_strength = mix(0.28, 1.05, metallic) * mix(1.0, 0.25, roughness);

    vec3 H0 = normalize(L0 + V);
    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);
    float s0 = pow(max(dot(N, H0), 0.0), shininess);
    float s1 = pow(max(dot(N, H1), 0.0), shininess * 0.6);
    float s2 = pow(max(dot(N, H2), 0.0), shininess * 0.8);
    vec3 specular = spec_tint * spec_strength * (key_col * s0 + fill_col * s1 * 0.35 + rim_col * s2 * 0.55);

    // Subtle Fresnel rim for glass / glossy materials
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 rim_glow = rim_col * fresnel * (alpha < 0.96 ? 0.55 : 0.14);
    float out_alpha = (alpha < 0.96) ? clamp(alpha + fresnel * 0.35, 0.18, 0.88) : 1.0;

    vec3 final_rgb = ambient + diffuse + specular + rim_glow;
    frag_color = vec4(clamp(final_rgb, 0.0, 1.0), out_alpha);
}
"""


@dataclass
class _GpuSubMesh:
    vao: int
    vbo_pos: int
    vbo_norm: int
    vertex_count: int
    color_rgba: tuple[float, float, float, float]
    metallic: float
    roughness: float


@dataclass
class _GpuModel:
    submeshes: list[_GpuSubMesh] = field(default_factory=list)


def _build_grid_and_axes_data(extent: float = 1.2, step: float = 0.1) -> np.ndarray:
    """Build interleaved float32 array [x, y, z, r, g, b, a] for XZ grid + XYZ center axes."""
    verts: list[tuple[float, float, float, float, float, float, float]] = []
    count = int(round(extent / step))
    for i in range(-count, count + 1):
        if i == 0:
            continue
        c = i * step
        alpha = 0.24 if (i % 5 == 0) else 0.10
        col = (0.45, 0.50, 0.56, alpha)
        verts.append((c, 0.0, -extent, *col))
        verts.append((c, 0.0, extent, *col))
        verts.append((-extent, 0.0, c, *col))
        verts.append((extent, 0.0, c, *col))

    # Center X (muted red), Z (muted blue), Y-up (muted emerald)
    rx = (0.76, 0.30, 0.32, 0.82)
    rz = (0.30, 0.54, 0.82, 0.82)
    ry = (0.25, 0.72, 0.56, 0.78)
    verts.extend([
        (-extent, 0.0005, 0.0, *rx),
        (extent, 0.0005, 0.0, *rx),
        (0.0, 0.0005, -extent, *rz),
        (0.0, 0.0005, extent, *rz),
        (0.0, 0.0, 0.0, *ry),
        (0.0, 0.28, 0.0, *ry),
    ])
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
                self._draw_hud_pill(painter, 12, 12, "BEFORE (Checkpoint)")
                self._draw_hud_pill(painter, mid_x + 12, 12, "AFTER (Current)")
            else:
                proj = "Ortho" if vp.camera.orthographic else "Persp"
                mode_lbl = vp.shading_mode.title()
                self._draw_hud_pill(painter, 10, 10, f"{vp.camera.view_label}  |  {proj}  |  {mode_lbl}")
                if vp._ref_label and vp._ref_opacity > 0.01:
                    self._draw_hud_pill(painter, 10, 36, f"Ref: {vp._ref_label} ({int(vp._ref_opacity * 100)}%)")

            if vp._model and not vp._model.is_empty:
                s = vp._model.stats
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

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self.camera = OrbitCamera()
        self.shading_mode: ShadingMode = "material"
        self.compare_mode: CompareMode = "none"

        self._model: LoadedModel | None = None
        self._compare_model: LoadedModel | None = None
        self._model_dirty = False
        self._compare_dirty = False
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
        if loaded and frame_camera and not loaded.is_empty:
            self.frame_model()
        if loaded:
            self.model_loaded.emit(loaded.stats)
        self.update()

    def clear_model(self) -> None:
        self._model = None
        self._compare_model = None
        self._model_dirty = True
        self._compare_dirty = True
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

    def set_shading_mode(self, mode: ShadingMode) -> None:
        self.shading_mode = mode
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
                if sm.vbo_pos:
                    GL.glDeleteBuffers(1, [sm.vbo_pos])
                if sm.vbo_norm:
                    GL.glDeleteBuffers(1, [sm.vbo_norm])
                if sm.vao:
                    GL.glDeleteVertexArrays(1, [sm.vao])
            except Exception:
                pass

    def _upload_model(self, model: LoadedModel | None) -> _GpuModel | None:
        if model is None or model.is_empty:
            return None
        gpu_submeshes: list[_GpuSubMesh] = []
        for sm in model.submeshes:
            pos = np.ascontiguousarray(sm.positions, dtype=np.float32)
            norm = np.ascontiguousarray(sm.normals, dtype=np.float32)
            if pos.size == 0 or norm.size == 0:
                continue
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

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindVertexArray(0)

            gpu_submeshes.append(
                _GpuSubMesh(
                    vao=vao,
                    vbo_pos=vbo_pos,
                    vbo_norm=vbo_norm,
                    vertex_count=int(pos.shape[0]),
                    color_rgba=sm.color_rgba,
                    metallic=sm.metallic,
                    roughness=sm.roughness,
                )
            )
        return _GpuModel(submeshes=gpu_submeshes)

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

        # Build static studio ground grid + XYZ axes VAO/VBO
        grid_data = _build_grid_and_axes_data()
        self._grid_vertex_count = int(grid_data.shape[0])
        self._grid_vao = int(GL.glGenVertexArrays(1))
        self._grid_vbo = int(GL.glGenBuffers(1))
        stride = 7 * 4  # 3 pos + 4 color float32

        GL.glBindVertexArray(self._grid_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, grid_data.nbytes, grid_data, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindVertexArray(0)

        self._model_dirty = self._model is not None
        self._compare_dirty = self._compare_model is not None
        self._gl_ready = True
        self.last_gl_error = int(GL.glGetError())

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_ready:
            return
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _compute_mvp(self, vw: int, vh: int) -> np.ndarray:
        aspect = float(vw) / max(1.0, float(vh))
        proj = self.camera.projection_matrix(aspect)
        view = self.camera.view_matrix()
        # Column-major for OpenGL GL_FALSE upload (numpy matmul gives row-major; transpose -> column-major)
        return np.ascontiguousarray((proj @ view).T, dtype=np.float32)

    def _draw_grid_and_axes(self, mvp_col_major: np.ndarray) -> None:
        if self._line_prog is None or self._grid_vao == 0:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glLineWidth(1.0)
        self._line_prog.bind()
        loc_mvp = self._line_prog.uniformLocation("u_mvp")
        GL.glUniformMatrix4fv(loc_mvp, 1, GL.GL_FALSE, mvp_col_major)
        GL.glBindVertexArray(self._grid_vao)
        GL.glDrawArrays(GL.GL_LINES, 0, self._grid_vertex_count)
        GL.glBindVertexArray(0)
        self._line_prog.release()
        GL.glDisable(GL.GL_BLEND)

    def _draw_gpu_model(self, gpu_model: _GpuModel | None, mvp_col_major: np.ndarray, mode: ShadingMode, ghost: bool = False) -> None:
        if gpu_model is None or not gpu_model.submeshes or self._mesh_prog is None:
            return

        cam_pos = self.camera.eye_position()
        self._mesh_prog.bind()
        loc_mvp = self._mesh_prog.uniformLocation("u_mvp")
        loc_cam = self._mesh_prog.uniformLocation("u_cam_pos")
        loc_col = self._mesh_prog.uniformLocation("u_base_color")
        loc_met = self._mesh_prog.uniformLocation("u_metallic")
        loc_rgh = self._mesh_prog.uniformLocation("u_roughness")
        loc_mod = self._mesh_prog.uniformLocation("u_mode")

        GL.glUniformMatrix4fv(loc_mvp, 1, GL.GL_FALSE, mvp_col_major)
        GL.glUniform3f(loc_cam, float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

        if ghost:
            GL.glEnable(GL.GL_BLEND)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glUniform1i(loc_mod, 2)
            GL.glUniform4f(loc_col, 0.92, 0.64, 0.26, 0.45)
            for sm in gpu_model.submeshes:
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
            GL.glUniform4f(loc_col, 0.25, 0.72, 0.63, 0.95)
            for sm in gpu_model.submeshes:
                GL.glBindVertexArray(sm.vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)
            GL.glBindVertexArray(0)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            self._mesh_prog.release()
            return

        shader_mode = 0 if mode == "solid" else 1
        GL.glUniform1i(loc_mod, shader_mode)

        opaque: list[_GpuSubMesh] = []
        translucent: list[_GpuSubMesh] = []
        for sm in gpu_model.submeshes:
            if mode == "material" and sm.color_rgba[3] < 0.96:
                translucent.append(sm)
            else:
                opaque.append(sm)

        # Pass 1: opaque geometry
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        for sm in opaque:
            r, g, b, a = sm.color_rgba
            GL.glUniform4f(loc_col, r, g, b, a)
            GL.glUniform1f(loc_met, sm.metallic)
            GL.glUniform1f(loc_rgh, sm.roughness)
            GL.glBindVertexArray(sm.vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)

        # Pass 2: translucent glass / liquid
        if translucent:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            for sm in translucent:
                r, g, b, a = sm.color_rgba
                GL.glUniform4f(loc_col, r, g, b, max(0.18, min(0.75, a)))
                GL.glUniform1f(loc_met, sm.metallic)
                GL.glUniform1f(loc_rgh, sm.roughness)
                GL.glBindVertexArray(sm.vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, sm.vertex_count)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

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

        dpr = self.devicePixelRatioF()
        pw = max(1, int(self.width() * dpr))
        ph = max(1, int(self.height() * dpr))

        GL.glClearColor(0.082, 0.090, 0.102, 1.0)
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
            self._draw_grid_and_axes(mvp_l)
            self._draw_gpu_model(self._gpu_compare, mvp_l, self.shading_mode)

            # Right half: After (current)
            GL.glScissor(half_w, 0, pw - half_w, ph)
            GL.glViewport(half_w, 0, pw - half_w, ph)
            mvp_r = self._compute_mvp(pw - half_w, ph)
            self._draw_grid_and_axes(mvp_r)
            self._draw_gpu_model(self._gpu_model, mvp_r, self.shading_mode)
            GL.glDisable(GL.GL_SCISSOR_TEST)
        else:
            GL.glViewport(0, 0, pw, ph)
            mvp = self._compute_mvp(pw, ph)
            self._draw_grid_and_axes(mvp)
            self._draw_gpu_model(self._gpu_model, mvp, self.shading_mode)
            if self.compare_mode == "ghost" and self._gpu_compare is not None:
                self._draw_gpu_model(self._gpu_compare, mvp, self.shading_mode, ghost=True)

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
        btn = event.button()
        mods = event.modifiers()
        if btn == Qt.MouseButton.MiddleButton or btn == Qt.MouseButton.RightButton:
            self._drag_mode = "pan"
        elif btn == Qt.MouseButton.LeftButton and (mods & Qt.KeyboardModifier.ShiftModifier):
            self._drag_mode = "pan"
        elif btn == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        else:
            self._drag_mode = ""

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._drag_mode:
            return
        pos = event.position().toPoint()
        dx = float(pos.x() - self._last_pos.x())
        dy = float(pos.y() - self._last_pos.y())
        self._last_pos = pos
        if self._drag_mode == "orbit":
            self.camera.orbit(dx, dy)
        elif self._drag_mode == "pan":
            self.camera.pan(dx, dy)
        self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_mode = ""

    def mouseDoubleClickEvent(self, _event: QMouseEvent) -> None:
        self.frame_model()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        if abs(delta) > 0.0:
            self.camera.zoom(delta)
            self.update()
