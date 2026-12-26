"""Professional dark charcoal + muted teal/emerald creative software theme and QPalette."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

_CHECK_ICON_PATH = (Path(__file__).resolve().parent / "assets" / "check_white.svg").as_posix()

BG_CANVAS = "#141618"
BG_PANEL = "#1B1E22"
BG_GROUP = "#1F2329"
BG_ELEVATED = "#23272D"
BG_INPUT = "#171A1E"
BORDER_SUBTLE = "#2E343D"
BORDER_STRONG = "#3C4450"
BORDER_FOCUS = "#2D9C8F"

TEXT_PRIMARY = "#E6EBF0"
TEXT_SECONDARY = "#A4AFBC"
TEXT_MUTED = "#8A94A0"
TEXT_DISABLED = "#5F6873"

ACCENT_TEAL = "#2D9C8F"
ACCENT_TEAL_HOVER = "#35B3A4"
ACCENT_EMERALD = "#34A87E"
WARN_AMBER = "#D29922"
ERR_CRIMSON = "#B84747"
ERR_CRIMSON_HOVER = "#CE5555"


def build_dark_palette() -> QPalette:
    """Explicit dark QPalette preventing Windows Light Mode fallbacks in Qt widgets & popups."""
    p = QPalette()
    canvas = QColor(BG_CANVAS)
    panel = QColor(BG_PANEL)
    elevated = QColor(BG_ELEVATED)
    inp = QColor(BG_INPUT)
    text = QColor(TEXT_PRIMARY)
    text_sec = QColor(TEXT_SECONDARY)
    text_dis = QColor(TEXT_DISABLED)
    accent = QColor(ACCENT_TEAL)
    border = QColor(BORDER_SUBTLE)

    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        p.setColor(group, QPalette.ColorRole.Window, panel)
        p.setColor(group, QPalette.ColorRole.WindowText, text)
        p.setColor(group, QPalette.ColorRole.Base, inp)
        p.setColor(group, QPalette.ColorRole.AlternateBase, QColor("#1A1D22"))
        p.setColor(group, QPalette.ColorRole.ToolTipBase, elevated)
        p.setColor(group, QPalette.ColorRole.ToolTipText, text)
        p.setColor(group, QPalette.ColorRole.Text, text)
        p.setColor(group, QPalette.ColorRole.Button, elevated)
        p.setColor(group, QPalette.ColorRole.ButtonText, text)
        p.setColor(group, QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
        p.setColor(group, QPalette.ColorRole.Highlight, accent)
        p.setColor(group, QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
        p.setColor(group, QPalette.ColorRole.Link, QColor(ACCENT_TEAL_HOVER))
        p.setColor(group, QPalette.ColorRole.PlaceholderText, QColor(TEXT_MUTED))
        p.setColor(group, QPalette.ColorRole.Midlight, border)
        p.setColor(group, QPalette.ColorRole.Dark, canvas)
        p.setColor(group, QPalette.ColorRole.Shadow, QColor("#0D0E10"))

    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#283439"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, text_sec)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor("#16191D"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, QColor("#1C1F23"))
    return p


def apply_theme(app: QApplication) -> None:
    """Apply Fusion style, dark QPalette, and cohesive Forge3D QSS across the entire app."""
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())
    app.setStyleSheet(FORGE3D_QSS)


FORGE3D_QSS = f"""
* {{
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 9pt;
}}

QMainWindow, QDialog, QMessageBox, QWidget#rootWidget {{
    background-color: {BG_CANVAS};
}}

QWidget#tabPage, QWidget#scrollHost, QWidget#scrollViewport {{
    background-color: {BG_PANEL};
    border: none;
}}

QScrollArea {{
    background-color: {BG_PANEL};
    border: none;
}}

QScrollArea > QWidget > QWidget {{
    background-color: {BG_PANEL};
}}

QAbstractScrollArea::corner {{
    background-color: {BG_PANEL};
    border: none;
}}

QMenuBar {{
    background-color: {BG_PANEL};
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 2px 6px;
}}

QMenuBar::item {{
    background: transparent;
    padding: 4px 8px;
    border-radius: 3px;
}}

QMenuBar::item:selected {{
    background-color: {BG_ELEVATED};
}}

QMenu {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_STRONG};
    padding: 4px;
}}

QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: 3px;
    color: {TEXT_PRIMARY};
}}

QMenu::item:selected {{
    background-color: {ACCENT_TEAL};
    color: #FFFFFF;
}}

QMenu::separator {{
    height: 1px;
    background-color: {BORDER_SUBTLE};
    margin: 4px 8px;
}}

QFrame#panel, QWidget#panel {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
}}

QFrame#navRail {{
    background-color: #16191D;
    border-right: 1px solid {BORDER_SUBTLE};
}}

QFrame#controlBar {{
    background-color: {BG_PANEL};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

QFrame#card {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
}}

QFrame#toolbarSep {{
    color: {BORDER_STRONG};
    background-color: {BORDER_STRONG};
    max-width: 1px;
    margin: 3px 3px;
}}

QLabel {{
    background-color: transparent;
    color: {TEXT_PRIMARY};
}}

QLabel#sectionTitle {{
    font-size: 8pt;
    font-weight: 600;
    color: {TEXT_SECONDARY};
    text-transform: uppercase;
    letter-spacing: 0.6px;
}}

QLabel#pageTitle {{
    font-size: 13pt;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}

QLabel#muted {{
    color: {TEXT_MUTED};
    font-size: 8.2pt;
}}

QLabel#secondary {{
    color: {TEXT_SECONDARY};
}}

QLabel#statusPill {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 8pt;
    font-weight: 600;
}}

QLabel#bannerUpcoming {{
    background-color: #21252B;
    border: 1px solid #39404A;
    border-left: 3px solid {WARN_AMBER};
    border-radius: 3px;
    padding: 6px 8px;
    color: {TEXT_SECONDARY};
    font-size: 8pt;
}}

QCheckBox {{
    background-color: transparent;
    color: {TEXT_PRIMARY};
    spacing: 7px;
    padding: 2px 0px;
}}

QCheckBox:disabled {{
    color: {TEXT_DISABLED};
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 3px;
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_STRONG};
}}

QCheckBox::indicator:hover {{
    border-color: {ACCENT_TEAL};
}}

QCheckBox::indicator:checked {{
    background-color: {ACCENT_TEAL};
    border-color: {ACCENT_TEAL_HOVER};
    image: url("{_CHECK_ICON_PATH}");
}}

QCheckBox::indicator:disabled {{
    background-color: #1A1D22;
    border-color: #2B3038;
}}

QPushButton {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    padding: 4px 10px;
    min-height: 22px;
    color: {TEXT_PRIMARY};
}}

QPushButton:hover {{
    background-color: #2C323A;
    border-color: #46505D;
}}

QPushButton:pressed {{
    background-color: #1E2228;
}}

QPushButton:disabled {{
    background-color: #1A1D21;
    border-color: #262B32;
    color: {TEXT_DISABLED};
}}

QPushButton:checked {{
    background-color: rgba(45, 156, 143, 0.24);
    border-color: {ACCENT_TEAL};
    color: #FFFFFF;
}}

QPushButton#toolbarBtn {{
    padding: 3px 8px;
    min-height: 24px;
    font-size: 8.3pt;
}}

QPushButton#cardBtn {{
    padding: 2px 4px;
    min-height: 20px;
    font-size: 7.7pt;
}}

QPushButton#primaryBtn {{
    background-color: {ACCENT_TEAL};
    border-color: {ACCENT_TEAL};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#primaryBtn:hover {{
    background-color: {ACCENT_TEAL_HOVER};
    border-color: {ACCENT_TEAL_HOVER};
}}

QPushButton#primaryBtn:disabled {{
    background-color: #203734;
    border-color: #284642;
    color: #7D9894;
}}

QPushButton#dangerBtn {{
    background-color: {ERR_CRIMSON};
    border-color: {ERR_CRIMSON};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton#dangerBtn:hover {{
    background-color: {ERR_CRIMSON_HOVER};
}}

QPushButton#navBtn {{
    background-color: transparent;
    border: none;
    border-left: 2px solid transparent;
    border-radius: 0px;
    text-align: left;
    padding: 7px 12px;
    color: {TEXT_SECONDARY};
    font-size: 9pt;
}}

QPushButton#navBtn:hover {{
    background-color: #20242A;
    color: {TEXT_PRIMARY};
}}

QPushButton#navBtn:checked {{
    background-color: rgba(45, 156, 143, 0.14);
    border-left: 2px solid {ACCENT_TEAL};
    color: {TEXT_PRIMARY};
    font-weight: 600;
}}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    padding: 3px 6px;
    color: {TEXT_PRIMARY};
    selection-background-color: {ACCENT_TEAL};
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {BORDER_FOCUS};
}}

QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: #16181C;
    border-color: #262B32;
    color: {TEXT_DISABLED};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
    background-color: transparent;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_STRONG};
    color: {TEXT_PRIMARY};
    selection-background-color: {ACCENT_TEAL};
    selection-color: #FFFFFF;
    outline: none;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER_SUBTLE};
    background-color: {BG_PANEL};
    border-radius: 3px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: #16191D;
    border: 1px solid {BORDER_SUBTLE};
    border-bottom: none;
    padding: 5px 12px;
    margin-right: 2px;
    color: {TEXT_SECONDARY};
    border-top-left-radius: 3px;
    border-top-right-radius: 3px;
}}

QTabBar::tab:selected {{
    background-color: {BG_PANEL};
    color: {TEXT_PRIMARY};
    border-bottom: 2px solid {ACCENT_TEAL};
}}

QTabBar::tab:hover:!selected {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}

QTableWidget, QListWidget, QTreeWidget {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    alternate-background-color: #1A1D22;
    gridline-color: #252A32;
    color: {TEXT_PRIMARY};
}}

QTableWidget::item:selected, QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: rgba(45, 156, 143, 0.28);
    color: #FFFFFF;
}}

QHeaderView::section {{
    background-color: {BG_ELEVATED};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
    border-right: 1px solid {BORDER_SUBTLE};
    padding: 4px 6px;
    color: {TEXT_SECONDARY};
    font-weight: 600;
    font-size: 8pt;
}}

QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    text-align: center;
    height: 15px;
    font-size: 8pt;
    color: {TEXT_PRIMARY};
}}

QProgressBar::chunk {{
    background-color: {ACCENT_TEAL};
    border-radius: 2px;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER_STRONG};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {ACCENT_TEAL};
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}

QSlider::handle:horizontal:hover {{
    background: {ACCENT_TEAL_HOVER};
}}

QSplitter::handle {{
    background-color: {BG_CANVAS};
}}

QSplitter::handle:hover {{
    background-color: {ACCENT_TEAL};
}}

QScrollBar:vertical {{
    background: {BG_PANEL};
    width: 9px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: #363D47;
    min-height: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: #485260;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar:horizontal {{
    background: {BG_PANEL};
    height: 9px;
}}

QScrollBar::handle:horizontal {{
    background: #363D47;
    min-width: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #485260;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QGroupBox {{
    background-color: {BG_GROUP};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
    margin-top: 10px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: {BG_GROUP};
    color: #B4BEC9;
}}

QToolTip {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_STRONG};
    color: {TEXT_PRIMARY};
    padding: 4px 6px;
}}

QStatusBar {{
    background-color: {BG_PANEL};
    border-top: 1px solid {BORDER_SUBTLE};
    color: {TEXT_SECONDARY};
    font-size: 8pt;
}}
"""
