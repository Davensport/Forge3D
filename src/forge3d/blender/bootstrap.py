"""Startup script executed inside Blender via --python to launch forge3d_bridge."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import bpy


def _remove_factory_startup_cube() -> None:
    """Remove ONLY Blender's untouched factory-startup Cube in clean Forge3D-owned sessions."""
    cube = bpy.data.objects.get("Cube")
    if cube is None or cube.type != "MESH" or cube.data is None:
        return
    if len(cube.data.vertices) == 8 and len(cube.data.polygons) == 6:
        mesh_data = cube.data
        bpy.data.objects.remove(cube, do_unlink=True)
        if mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)


def _bootstrap() -> None:
    addon_root = os.environ.get("FORGE3D_ADDON_ROOT", "")
    if addon_root:
        p = str(Path(addon_root).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    if os.environ.get("FORGE3D_CLEAN_STARTUP") == "1":
        _remove_factory_startup_cube()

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
