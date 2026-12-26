"""Qt application bootstrap, OpenGL 3.3 Core configuration, High-DPI, and global error dialog."""

from __future__ import annotations

import logging
import sys
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMessageBox

from forge3d import __app_name__, __version__
from forge3d.config.logging_setup import configure_logging
from forge3d.config.settings import AppSettings
from forge3d.ui.main_window import MainWindow
from forge3d.ui.theme import apply_theme

logger = logging.getLogger(__name__)


def _install_exception_hook(app: QApplication) -> None:
    def _handle_exc(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled exception:\n%s", tb_text)
        try:
            QMessageBox.critical(
                None,
                "Forge3D Unexpected Error",
                f"{exc_type.__name__}: {exc_value}\n\nDetails were written to the Forge3D log file.",
            )
        except Exception:
            pass

    sys.excepthook = _handle_exc


def configure_gl_surface_format() -> QSurfaceFormat:
    """Configure modern OpenGL 3.3 Core Profile surface format for hardware-accelerated viewport."""
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    QSurfaceFormat.setDefaultFormat(fmt)
    return fmt


def run_gui() -> int:
    log_path = configure_logging()
    logger.info("Starting %s v%s (log: %s)", __app_name__, __version__, log_path)

    configure_gl_surface_format()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Forge3D")
    apply_theme(app)
    _install_exception_hook(app)

    settings = AppSettings.load()
    window = MainWindow(settings=settings, start_monitor=True)
    window.show()
    return app.exec()
