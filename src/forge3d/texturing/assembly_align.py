"""Universal non-destructive rigid-attachment alignment & isolation variant exporter.

Adjusts derived GLB copies only — never mutates immutable source masters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def _node_world_bounds(scene: trimesh.Scene, node_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xf, gname = scene.graph.get(node_name)
    geom = scene.geometry[gname]
    pts = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), xf)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return mn, mx, 0.5 * (mn + mx)


def _match_node(scene: trimesh.Scene, name: str) -> str:
    if name in scene.graph.nodes:
        return name
    nl = name.lower()
    for n in scene.graph.nodes:
        if nl in n.lower():
            return n
    raise KeyError(f"Node '{name}' not found in GLB scene graph: {list(scene.graph.nodes)}")


def align_rigid_attachment_to_socket(
    glb_path: str | Path,
    output_glb_path: str | Path,
    attachment_node_name: str,
    host_node_name: str,
    *,
    contact_axis: int = 2,
    contact_side: int = 1,
    center_axes: tuple[int, ...] = (0,),
    embed_fraction: float = 0.08,
    preserve_scale: bool = True,
) -> dict[str, Any]:
    """Center & seat a floating rigid attachment flush against its host contact surface.

    Operates strictly in glTF Y-up world space by updating ONLY the attachment node's
    local transform under its existing Socket_* parent (zero mutation to host or sockets).
    """
    src = Path(glb_path).resolve()
    dst = Path(output_glb_path).resolve()
    if src == dst:
        raise ValueError("output_glb_path must differ from immutable source glb_path.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    scene = trimesh.load(str(src), force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        raise ValueError("Expected multi-node scene GLB.")

    att_node = _match_node(scene, attachment_node_name)
    host_node = _match_node(scene, host_node_name)

    h_min, h_max, h_ctr = _node_world_bounds(scene, host_node)
    a_min_b, a_max_b, a_ctr_b = _node_world_bounds(scene, att_node)
    a_size = a_max_b - a_min_b

    # Compute desired world translation delta
    delta = np.zeros(3, dtype=np.float64)
    for ax in center_axes:
        delta[ax] = float(h_ctr[ax] - a_ctr_b[ax])

    # Seat attachment contact face flush with host face (slight embed avoids hairline gap)
    embed = float(a_size[contact_axis]) * float(embed_fraction)
    if contact_side >= 0:
        # Host face at h_max[axis], attachment back face at a_min[axis]
        delta[contact_axis] = float((h_max[contact_axis] - embed) - a_min_b[contact_axis])
    else:
        delta[contact_axis] = float((h_min[contact_axis] + embed) - a_max_b[contact_axis])

    # Convert world delta into attachment node's parent local frame
    parent = scene.graph.transforms.parents.get(att_node)
    if parent is None:
        parent = scene.graph.base_frame
    p_xf, _ = scene.graph.get(parent)
    local_xf, geom_name = scene.graph.get(frame_to=att_node, frame_from=parent)
    world_att_xf = p_xf @ local_xf
    new_world_xf = world_att_xf.copy()
    new_world_xf[:3, 3] = new_world_xf[:3, 3] + delta
    if not preserve_scale:
        pass
    new_local_xf = np.linalg.inv(p_xf) @ new_world_xf
    scene.graph.update(frame_to=att_node, frame_from=parent, matrix=new_local_xf, geometry=geom_name)

    a_min_a, a_max_a, a_ctr_a = _node_world_bounds(scene, att_node)
    scene.export(str(dst), file_type="glb")

    return {
        "source_glb": str(src),
        "output_glb": str(dst),
        "attachment_node": att_node,
        "host_node": host_node,
        "delta_world": [round(float(x), 5) for x in delta],
        "host_bounds_min": [round(float(x), 5) for x in h_min],
        "host_bounds_max": [round(float(x), 5) for x in h_max],
        "before_bounds_min": [round(float(x), 5) for x in a_min_b],
        "before_bounds_max": [round(float(x), 5) for x in a_max_b],
        "before_center": [round(float(x), 5) for x in a_ctr_b],
        "after_bounds_min": [round(float(x), 5) for x in a_min_a],
        "after_bounds_max": [round(float(x), 5) for x in a_max_a],
        "after_center": [round(float(x), 5) for x in a_ctr_a],
    }


def export_detached_or_hidden_variant(
    glb_path: str | Path,
    output_glb_path: str | Path,
    *,
    hide_nodes: list[str] | None = None,
    detach_offsets: dict[str, list[float]] | None = None,
) -> Path:
    """Create a non-destructive variant GLB with specified rigid nodes hidden or offset."""
    src = Path(glb_path).resolve()
    dst = Path(output_glb_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(str(src), force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        raise ValueError("Expected multi-node scene GLB.")

    hide_lower = [h.lower() for h in (hide_nodes or [])]
    out = trimesh.Scene()
    for gname, geom in scene.geometry.items():
        out.geometry[gname] = geom

    for nd in scene.graph.nodes:
        if nd == scene.graph.base_frame:
            continue
        par = scene.graph.transforms.parents.get(nd)
        if par is None:
            continue
        xf, gn = scene.graph.get(frame_to=nd, frame_from=par)
        if any(hl in nd.lower() for hl in hide_lower):
            # Keep transform node as empty so hierarchy remains intact, omit geometry
            out.graph.update(frame_to=nd, frame_from=par, matrix=xf, geometry=None)
            continue
        xf_out = xf.copy()
        if detach_offsets:
            for k, off in detach_offsets.items():
                if k.lower() in nd.lower():
                    p_xf, _ = scene.graph.get(par)
                    w_xf = p_xf @ xf_out
                    w_xf[:3, 3] = w_xf[:3, 3] + np.asarray(off, dtype=np.float64)
                    xf_out = np.linalg.inv(p_xf) @ w_xf
                    break
        out.graph.update(frame_to=nd, frame_from=par, matrix=xf_out, geometry=gn)
    out.export(str(dst), file_type="glb")
    return dst
