"""Qt application bootstrap, High-DPI configuration, and global error dialog."""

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
from forge3d.ui.theme import FORGE3D_QSS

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


def run_gui() -> int:
    log_path = configure_logging()
    logger.info("Starting %s v%s (log: %s)", __app_name__, __version__, log_path)

    # Compatibility OpenGL format works reliably with studio lighting on all Windows GPU drivers
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setVersion(2, 1)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    QSurfaceFormat.setDefaultFormat(fmt)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Forge3D")
    app.setStyle("Fusion")
    app.setStyleSheet(FORGE3D_QSS)
    _install_exception_hook(app)

    settings = AppSettings.load()
    window = MainWindow(settings=settings, start_monitor=True)
    window.show()
    return app.exec()
