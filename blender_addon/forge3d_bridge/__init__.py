"""Forge3D Bridge Blender 5.2 Add-on (stdlib + bpy/bmesh/mathutils only)."""

bl_info = {
    "name": "Forge3D Bridge",
    "author": "Forge3D Contributors",
    "version": (0, 1, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Forge3D",
    "description": "Authenticated local-only IPC bridge between Forge3D Desktop and Blender",
    "category": "Development",
}

import bpy

from . import server


class FORGE3D_PT_BridgePanel(bpy.types.Panel):
    bl_label = "Forge3D Bridge"
    bl_idname = "FORGE3D_PT_bridge_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Forge3D"

    def draw(self, context):
        layout = self.layout
        status = server.get_bridge_status()
        box = layout.box()
        state = "Connected" if status["running"] else "Stopped"
        box.label(text=f"Status: {state}")
        box.label(text=f"Mode: {status['mode']}")
        box.label(text=f"Port: {status['port']}")
        box.label(text=f"Last Tool: {status['last_tool'] or 'None'}")
        box.label(text=f"Calls: {status['calls_handled']}")


_CLASSES = (FORGE3D_PT_BridgePanel,)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    server.stop_server()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
