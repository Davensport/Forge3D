"""Startup script executed inside Blender via --python to launch forge3d_bridge."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import bpy


def _bootstrap() -> None:
    addon_root = os.environ.get("FORGE3D_ADDON_ROOT", "")
    if addon_root:
        p = str(Path(addon_root).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    import forge3d_bridge
    from forge3d_bridge import server

    if not bpy.app.background:
        try:
            forge3d_bridge.register()
        except ValueError:
            pass

    server.start_server()
    if bpy.app.background:
        server.run_background_loop()


if __name__ == "__main__":
    _bootstrap()
