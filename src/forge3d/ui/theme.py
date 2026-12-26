"""Professional dark charcoal + muted teal/emerald creative software theme."""

from __future__ import annotations

BG_CANVAS = "#141618"
BG_PANEL = "#1B1E22"
BG_ELEVATED = "#23272D"
BG_INPUT = "#171A1E"
BORDER_SUBTLE = "#2E343D"
BORDER_FOCUS = "#2D9C8F"

TEXT_PRIMARY = "#E6EBF0"
TEXT_SECONDARY = "#9CA6B2"
TEXT_MUTED = "#6C7682"

ACCENT_TEAL = "#2D9C8F"
ACCENT_TEAL_HOVER = "#35B3A4"
ACCENT_EMERALD = "#34A87E"
WARN_AMBER = "#D29922"
ERR_CRIMSON = "#B84747"
ERR_CRIMSON_HOVER = "#CE5555"

FORGE3D_QSS = f"""
* {{
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 9pt;
}}

QMainWindow, QDialog, QWidget#rootWidget {{
    background-color: {BG_CANVAS};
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
    border: 1px solid {BORDER_SUBTLE};
    padding: 4px;
}}

QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: 3px;
}}

QMenu::item:selected {{
    background-color: {ACCENT_TEAL};
    color: #FFFFFF;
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

QLabel#sectionTitle {{
    font-size: 8.5pt;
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
    font-size: 8.5pt;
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

QPushButton {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    padding: 4px 10px;
    min-height: 22px;
}}

QPushButton:hover {{
    background-color: #2C323A;
    border-color: #434C59;
}}

QPushButton:pressed {{
    background-color: #1F2329;
}}

QPushButton:disabled {{
    background-color: #1C1F23;
    border-color: #262B32;
    color: {TEXT_MUTED};
}}

QPushButton:checked {{
    background-color: rgba(45, 156, 143, 0.22);
    border-color: {ACCENT_TEAL};
    color: #FFFFFF;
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
    selection-background-color: {ACCENT_TEAL};
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {BORDER_FOCUS};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER_SUBTLE};
    background-color: {BG_PANEL};
    border-radius: 3px;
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
}}

QTableWidget, QListWidget, QTreeWidget {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    alternate-background-color: #1A1D22;
    gridline-color: #252A32;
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
}}

QProgressBar::chunk {{
    background-color: {ACCENT_TEAL};
    border-radius: 2px;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER_SUBTLE};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {ACCENT_TEAL};
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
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

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QGroupBox {{
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
    margin-top: 8px;
    padding: 8px 6px 6px 6px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
}}

QToolTip {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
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
