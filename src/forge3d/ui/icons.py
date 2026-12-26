"""Programmatic crisp high-DPI icons for Forge3D toolbar controls."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF, QRadialGradient


def _make_pixmap(size: int = 32) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    return pm


def make_icon(kind: str, color: str = "#D0D8E0") -> QIcon:
    """Create a crisp 2x vector icon rendered via QPainter."""
    size = 32
    pm = _make_pixmap(size)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(color)
    teal = QColor("#35B3A4")

    if kind == "solid":
        p.setPen(QPen(c, 1.8))
        p.setBrush(QColor("#8E98A4"))
        p.drawEllipse(QRectF(5, 5, 22, 22))
    elif kind == "material":
        grad = QRadialGradient(12, 11, 14)
        grad.setColorAt(0.0, QColor("#E2F5F2"))
        grad.setColorAt(0.45, teal)
        grad.setColorAt(1.0, QColor("#1A3F3B"))
        p.setPen(QPen(c, 1.4))
        p.setBrush(grad)
        p.drawEllipse(QRectF(5, 5, 22, 22))
    elif kind == "wireframe":
        p.setPen(QPen(teal, 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(6, 10, 14, 14))
        p.drawRect(QRectF(12, 6, 14, 14))
        p.drawLine(6, 10, 12, 6)
        p.drawLine(20, 10, 26, 6)
        p.drawLine(6, 24, 12, 20)
        p.drawLine(20, 24, 26, 20)
    elif kind == "ortho":
        p.setPen(QPen(c, 2.0))
        p.drawRect(QRectF(7, 7, 18, 18))
        p.setPen(QPen(teal, 1.6))
        p.drawLine(7, 16, 25, 16)
        p.drawLine(16, 7, 16, 25)
    elif kind == "persp":
        p.setPen(QPen(c, 2.0))
        p.drawPolygon(QPolygonF([QPointF(10, 7), QPointF(22, 7), QPointF(27, 25), QPointF(5, 25)]))
        p.setPen(QPen(teal, 1.5))
        p.drawLine(16, 7, 16, 25)
    elif kind == "frame":
        p.setPen(QPen(c, 2.2))
        for x0, y0, dx, dy in (
            (5, 5, 7, 7),
            (27, 5, -7, 7),
            (5, 27, 7, -7),
            (27, 27, -7, -7),
        ):
            p.drawLine(x0, y0, x0 + dx, y0)
            p.drawLine(x0, y0, x0, y0 + dy)
        p.setBrush(teal)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(13, 13, 6, 6))
    elif kind == "import":
        p.setPen(QPen(c, 2.2))
        p.drawLine(16, 5, 16, 19)
        p.drawPolyline(QPolygonF([QPointF(10, 14), QPointF(16, 20), QPointF(22, 14)]))
        p.drawPolyline(QPolygonF([QPointF(6, 21), QPointF(6, 26), QPointF(26, 26), QPointF(26, 21)]))
    elif kind == "cube_view":
        p.setPen(QPen(c, 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(
            QPolygonF([QPointF(16, 5), QPointF(26, 10), QPointF(26, 22), QPointF(16, 27), QPointF(6, 22), QPointF(6, 10)])
        )
        p.setPen(QPen(teal, 1.5))
        p.drawLine(16, 16, 16, 27)
        p.drawLine(16, 16, 6, 10)
        p.drawLine(16, 16, 26, 10)

    p.end()
    return QIcon(pm)
