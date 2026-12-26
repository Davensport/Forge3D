"""Genuine interactive OpenGL 3D viewport widget (PySide6 QOpenGLWidget + PyOpenGL)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt, QPoint, QRect, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QWheelEvent, QMouseEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from forge3d.core.models import MeshStats
from forge3d.viewport.camera import OrbitCamera
from forge3d.viewport.mesh_loader import LoadedModel, SubMeshData, load_model_file

logger = logging.getLogger(__name__)

ShadingMode = Literal["solid", "material", "wireframe"]
CompareMode = Literal["none", "ghost", "split"]


class GLViewportWidget(QOpenGLWidget):
    """Interactive studio 3D viewport supporting orbit/pan/zoom, shading modes, compare, and ref overlay."""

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

        self._ref_pixmap: QPixmap | None = None
        self._ref_opacity: float = 0.35
        self._ref_label: str = ""

        self._last_pos = QPoint()
        self._drag_mode: str = ""
        self._gl_ready = False

    # --- Public API ---
    def load_model(self, path: str | Path, frame_camera: bool = False) -> LoadedModel:
        loaded = load_model_file(path)
        was_empty = self._model is None or self._model.is_empty
        self._model = loaded
        if frame_camera or was_empty:
            self.frame_model()
        self.model_loaded.emit(loaded.stats)
        self.update()
        return loaded

    def set_model(self, loaded: LoadedModel | None, frame_camera: bool = True) -> None:
        self._model = loaded
        if loaded and frame_camera and not loaded.is_empty:
            self.frame_model()
        if loaded:
            self.model_loaded.emit(loaded.stats)
        self.update()

    def clear_model(self) -> None:
        self._model = None
        self._compare_model = None
        self.update()

    def load_compare_model(self, path: str | Path | None) -> None:
        if path is None:
            self._compare_model = None
        else:
            self._compare_model = load_model_file(path)
        self.update()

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

    # --- OpenGL Lifecycle ---
    def initializeGL(self) -> None:
        try:
            GL.glClearColor(0.082, 0.090, 0.102, 1.0)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glEnable(GL.GL_NORMALIZE)
            GL.glEnable(GL.GL_LINE_SMOOTH)
            GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

            # Studio 3-point lighting setup
            GL.glEnable(GL.GL_LIGHT0)
            GL.glEnable(GL.GL_LIGHT1)
            GL.glEnable(GL.GL_LIGHT2)
            GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, [0.22, 0.24, 0.27, 1.0])
            GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
            self._gl_ready = True
        except Exception as exc:
            logger.warning("OpenGL initialization warning: %s", exc)
            self._gl_ready = False

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_ready:
            return
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _apply_camera(self, viewport_rect: tuple[int, int, int, int]) -> None:
        x, y, vw, vh = viewport_rect
        GL.glViewport(x, y, max(1, vw), max(1, vh))
        aspect = float(vw) / max(1.0, float(vh))

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(self.camera.projection_matrix(aspect).T)

        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(self.camera.view_matrix().T)

        # Position studio lights in world space after loading view matrix
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [3.0, 4.5, 4.0, 0.0])  # Key
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.95, 0.94, 0.92, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, [0.85, 0.88, 0.90, 1.0])

        GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, [-3.5, 2.0, 1.5, 0.0])  # Cool Fill
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, [0.34, 0.42, 0.50, 1.0])
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_SPECULAR, [0.18, 0.22, 0.26, 1.0])

        GL.glLightfv(GL.GL_LIGHT2, GL.GL_POSITION, [0.5, 3.0, -4.5, 0.0])  # Teal Rim
        GL.glLightfv(GL.GL_LIGHT2, GL.GL_DIFFUSE, [0.28, 0.52, 0.49, 1.0])
        GL.glLightfv(GL.GL_LIGHT2, GL.GL_SPECULAR, [0.30, 0.45, 0.43, 1.0])

    def _draw_grid_and_axes(self) -> None:
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        extent = 1.2
        step = 0.1
        count = int(round(extent / step))
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        for i in range(-count, count + 1):
            coord = i * step
            is_major = i % 5 == 0
            if i == 0:
                continue
            alpha = 0.22 if is_major else 0.10
            GL.glColor4f(0.45, 0.50, 0.56, alpha)
            GL.glVertex3f(coord, 0.0, -extent)
            GL.glVertex3f(coord, 0.0, extent)
            GL.glVertex3f(-extent, 0.0, coord)
            GL.glVertex3f(extent, 0.0, coord)

        # Center X (muted red), Z (muted blue), Y up (muted emerald)
        GL.glLineWidth(1.6)
        GL.glColor4f(0.72, 0.29, 0.30, 0.75)
        GL.glVertex3f(-extent, 0.0005, 0.0)
        GL.glVertex3f(extent, 0.0005, 0.0)
        GL.glColor4f(0.28, 0.50, 0.78, 0.75)
        GL.glVertex3f(0.0, 0.0005, -extent)
        GL.glVertex3f(0.0, 0.0005, extent)
        GL.glColor4f(0.25, 0.68, 0.54, 0.65)
        GL.glVertex3f(0.0, 0.0, 0.0)
        GL.glVertex3f(0.0, 0.25, 0.0)
        GL.glEnd()
        GL.glDisable(GL.GL_BLEND)

    def _draw_submesh_arrays(self, sm: SubMeshData) -> None:
        if sm.positions.size == 0:
            return
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, sm.positions)
        GL.glNormalPointer(GL.GL_FLOAT, 0, sm.normals)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(sm.positions))
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    def _draw_model(self, model: LoadedModel, mode: ShadingMode, ghost: bool = False) -> None:
        if model.is_empty:
            return

        if ghost:
            GL.glDisable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_BLEND)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glLineWidth(1.0)
            GL.glColor4f(0.92, 0.64, 0.26, 0.42)
            for sm in model.submeshes:
                self._draw_submesh_arrays(sm)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glDisable(GL.GL_BLEND)
            return

        if mode == "wireframe":
            GL.glDisable(GL.GL_LIGHTING)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glLineWidth(1.0)
            GL.glColor4f(0.29, 0.72, 0.64, 0.90)
            for sm in model.submeshes:
                self._draw_submesh_arrays(sm)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            return

        GL.glEnable(GL.GL_LIGHTING)
        opaque: list[SubMeshData] = []
        translucent: list[SubMeshData] = []
        for sm in model.submeshes:
            if mode == "material" and sm.color_rgba[3] < 0.96:
                translucent.append(sm)
            else:
                opaque.append(sm)

        # Pass 1: opaque geometry
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        for sm in opaque:
            if mode == "solid":
                GL.glColor4f(0.68, 0.71, 0.74, 1.0)
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [0.22, 0.22, 0.24, 1.0])
                GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 24.0)
            else:
                r, g, b, _a = sm.color_rgba
                GL.glColor4f(r, g, b, 1.0)
                spec_strength = 0.25 + 0.70 * sm.metallic + 0.25 * (1.0 - sm.roughness)
                shininess = max(4.0, min(120.0, (1.0 - sm.roughness) * 96.0 + 8.0))
                if sm.metallic > 0.5:
                    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [r * spec_strength, g * spec_strength, b * spec_strength, 1.0])
                else:
                    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [spec_strength * 0.6, spec_strength * 0.6, spec_strength * 0.6, 1.0])
                GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, shininess)
            self._draw_submesh_arrays(sm)

        # Pass 2: translucent glass / liquid geometry
        if translucent:
            GL.glEnable(GL.GL_BLEND)
            GL.glDepthMask(GL.GL_FALSE)
            for sm in translucent:
                r, g, b, a = sm.color_rgba
                GL.glColor4f(r, g, b, max(0.18, min(0.75, a)))
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [0.95, 0.98, 1.0, 1.0])
                GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 96.0)
                self._draw_submesh_arrays(sm)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        GL.glDisable(GL.GL_LIGHTING)

    def paintGL(self) -> None:
        if not self._gl_ready:
            return
        dpr = self.devicePixelRatioF()
        pw = max(1, int(self.width() * dpr))
        ph = max(1, int(self.height() * dpr))

        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        if self.compare_mode == "split" and self._compare_model is not None:
            half_w = pw // 2
            # Left half: Before (checkpoint)
            GL.glEnable(GL.GL_SCISSOR_TEST)
            GL.glScissor(0, 0, half_w, ph)
            self._apply_camera((0, 0, half_w, ph))
            self._draw_grid_and_axes()
            self._draw_model(self._compare_model, self.shading_mode)

            # Right half: After (current)
            GL.glScissor(half_w, 0, pw - half_w, ph)
            self._apply_camera((half_w, 0, pw - half_w, ph))
            self._draw_grid_and_axes()
            if self._model:
                self._draw_model(self._model, self.shading_mode)
            GL.glDisable(GL.GL_SCISSOR_TEST)
        else:
            self._apply_camera((0, 0, pw, ph))
            self._draw_grid_and_axes()
            if self._model:
                self._draw_model(self._model, self.shading_mode)
            if self.compare_mode == "ghost" and self._compare_model is not None:
                self._draw_model(self._compare_model, self.shading_mode, ghost=True)

        # Draw 2D Reference Overlay & minimal HUD via QPainter
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if self._ref_pixmap is not None and self._ref_opacity > 0.01:
                painter.save()
                painter.setOpacity(self._ref_opacity)
                scaled = self._ref_pixmap.scaled(
                    self.width() - 40,
                    self.height() - 40,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                ox = (self.width() - scaled.width()) // 2
                oy = (self.height() - scaled.height()) // 2
                painter.drawPixmap(ox, oy, scaled)
                painter.restore()

            if self.compare_mode == "split" and self._compare_model is not None:
                mid_x = self.width() // 2
                painter.setPen(QPen(QColor(45, 156, 143, 210), 1.5))
                painter.drawLine(mid_x, 0, mid_x, self.height())
                self._draw_hud_pill(painter, 12, 12, "BEFORE (Checkpoint)")
                self._draw_hud_pill(painter, mid_x + 12, 12, "AFTER (Current)")
            else:
                proj = "Ortho" if self.camera.orthographic else "Persp"
                mode_lbl = self.shading_mode.title()
                self._draw_hud_pill(painter, 10, 10, f"{self.camera.view_label}  |  {proj}  |  {mode_lbl}")
                if self._ref_label and self._ref_opacity > 0.01:
                    self._draw_hud_pill(painter, 10, 36, f"Ref: {self._ref_label} ({int(self._ref_opacity * 100)}%)")

            if self._model and not self._model.is_empty:
                s = self._model.stats
                stat_txt = (
                    f"{s.vertex_count:,} verts  |  {s.triangle_count:,} tris  |  "
                    f"{s.object_count} obj  |  {len(s.material_names)} mat"
                )
                self._draw_hud_pill(painter, 10, self.height() - 32, stat_txt)
            else:
                painter.setPen(QColor(138, 148, 160))
                font = QFont("Segoe UI", 10)
                painter.setFont(font)
                painter.drawText(
                    QRect(0, self.height() // 2 - 20, self.width(), 40),
                    Qt.AlignmentFlag.AlignCenter,
                    "No mesh loaded — Import GLB/OBJ or run the Medieval Potion Bottle demo",
                )
        finally:
            painter.end()

    def _draw_hud_pill(self, painter: QPainter, x: int, y: int, text: str) -> None:
        font = QFont("Segoe UI", 8)
        painter.setFont(font)
        fm = painter.fontMetrics()
        w = fm.horizontalAdvance(text) + 14
        h = 21
        painter.setPen(QPen(QColor(46, 52, 61, 180), 1))
        painter.setBrush(QColor(20, 22, 24, 185))
        painter.drawRoundedRect(x, y, w, h, 4, 4)
        painter.setPen(QColor(198, 206, 214))
        painter.drawText(x + 7, y + h - 6, text)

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
