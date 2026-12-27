"""Tier 2 real Blender 5.2 integration tests for Milestone 4.5A component ops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.refinement.sandbox import compute_file_sha256


def _require_blender() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 executable not found.")
    return installs[0].executable


def _gltf_zup_to_yup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convert a Blender Z-up synthetic fixture into glTF Y-up before GLB export."""
    verts = mesh.vertices.copy()
    x, y, z = verts[:, 0].copy(), verts[:, 1].copy(), verts[:, 2].copy()
    verts[:, 0] = x
    verts[:, 1] = z
    verts[:, 2] = -y
    mesh.vertices = verts
    return mesh


def _make_synthetic_bust_glb(path: Path) -> Path:
    """Create a continuous sculpted torso-neck-head shape + separate shoulder armor box."""
    # Single continuous watertight mesh representing organic neck/head transition
    body = trimesh.creation.cylinder(radius=0.22, height=1.5, sections=28)
    body = body.subdivide()
    verts = body.vertices.copy()
    # Widen bottom into torso, pinch neck around z=0.25, widen head above z=0.45, lean forward above neck
    z = verts[:, 2]
    r_scale = np.where(z < 0.05, 2.2, np.where(z < 0.35, 0.72, 1.35))
    y_shift = np.where(z > 0.15, -0.18 * np.clip((z - 0.15) / 0.6, 0.0, 1.0), 0.0)
    verts[:, 0] *= r_scale
    verts[:, 1] = verts[:, 1] * r_scale + y_shift
    body.vertices = verts
    # Separate shoulder armor piece (must remain protected on base!)
    armor = trimesh.creation.box(extents=(1.2, 0.45, 0.25))
    armor.apply_translation([0.0, 0.0, -0.05])
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([body, armor]))
    comb.export(str(path), file_type="glb")
    return path


def _make_synthetic_pedestal_head_glb(path: Path) -> Path:
    """Create a bust with wide pedestal base, narrow neck pinch, head, micro-speck, and medium detail."""
    pedestal = trimesh.creation.cylinder(radius=0.75, height=0.22, sections=24)
    pedestal.apply_translation([0.0, 0.0, -0.88])
    neck = trimesh.creation.cylinder(radius=0.38, height=0.45, sections=24)
    neck.apply_translation([0.0, 0.0, -0.58])
    head = trimesh.creation.icosphere(subdivisions=4, radius=0.58)
    head.apply_translation([0.0, 0.0, 0.12])
    micro = trimesh.creation.cone(radius=0.003, height=0.003, sections=3)
    micro.apply_translation([0.55, 0.20, 0.65])
    detail = trimesh.creation.icosphere(subdivisions=2, radius=0.12)
    detail.apply_translation([0.48, -0.32, 0.42])
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([pedestal, neck, head, micro, detail]))
    comb.export(str(path), file_type="glb")
    return path


def _make_synthetic_chest_with_lock_glb(path: Path) -> Path:
    body = trimesh.creation.box(extents=(1.6, 1.2, 1.0))
    lock = trimesh.creation.box(extents=(0.36, 0.16, 0.36))
    lock.apply_translation([0.0, -0.68, 0.0])
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([body, lock]))
    comb.export(str(path), file_type="glb")
    return path


def _make_parallel_cylinders_glb(path: Path) -> Path:
    c1 = trimesh.creation.cylinder(radius=0.12, height=0.8, sections=20)
    c1.apply_translation([-0.20, 0.0, 0.0])
    c2 = trimesh.creation.cylinder(radius=0.12, height=0.8, sections=20)
    c2.apply_translation([0.20, 0.0, 0.0])
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([c1, c2]))
    comb.export(str(path), file_type="glb")
    return path


@pytest.mark.blender
def test_phase45a_preview_and_extract_all_modes(tmp_path: Path) -> None:
    exe = _require_blender()
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=35.0)

        # 1. Tilted oriented plane on synthetic bust (with protected shoulder/torso box)
        bust_glb = _make_synthetic_bust_glb(tmp_path / "bust.glb")
        bust_sha = compute_file_sha256(bust_glb)
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(bust_glb), "merge_vertices": False})

        prot = [{"label": "shoulders_torso", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.25]}]
        cut_plane = {
            "selection_mode": "oriented_plane",
            "plane_origin": [0.0, -0.06, 0.36],
            "plane_normal": [0.0, -0.30, 0.95],
            "keep_primary_island_only": True,
            "protected_aabbs": prot,
        }
        prev = bridge.execute_tool(
            "preview_region_selection",
            {"cut_spec": cut_plane, "preview_glb_path": str(tmp_path / "bust_preview.glb")},
        )
        assert prev["selected_face_count"] > 50
        assert prev["base_face_count"] > 10
        assert prev["protected_breach_count"] == 0
        assert Path(prev["preview_glb_path"]).exists()

        ext = bridge.execute_tool(
            "extract_component_region",
            {
                "cut_spec": cut_plane,
                "extracted_glb_path": str(tmp_path / "head_ext.glb"),
                "trimmed_base_glb_path": str(tmp_path / "body_trim.glb"),
                "export_normals": False,
            },
        )
        assert ext["protected_breach_count"] == 0
        assert ext["extracted_boundary_metrics"]["boundary_vertex_count"] > 4
        assert ext["extracted_boundary_metrics"]["edge_length_mean"] > 0.0
        assert Path(ext["extracted_glb_path"]).exists()
        assert Path(ext["trimmed_base_glb_path"]).exists()
        # Verify export_normals=False does not inflate vertex count
        ext_loaded = trimesh.load(str(ext["extracted_glb_path"]), force="mesh", process=False)
        assert len(ext_loaded.vertices) <= ext["extracted_boundary_metrics"]["total_vertex_count"] * 1.15
        # Original file untouched
        assert compute_file_sha256(bust_glb) == bust_sha

        # 2. Oriented box on synthetic chest front lock
        chest_glb = _make_synthetic_chest_with_lock_glb(tmp_path / "chest.glb")
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(chest_glb), "merge_vertices": False})
        cut_box = {
            "selection_mode": "oriented_box",
            "box_center": [0.0, -0.68, 0.0],
            "box_extents": [0.46, 0.24, 0.46],
            "box_rotation_euler_deg": [0.0, 0.0, 0.0],
            "protected_aabbs": [{"label": "chest_body", "min": [-2.0, -0.55, -2.0], "max": [2.0, 2.0, 2.0]}],
        }
        chest_ext = bridge.execute_tool(
            "extract_component_region",
            {
                "cut_spec": cut_box,
                "extracted_glb_path": str(tmp_path / "lock_ext.glb"),
                "trimmed_base_glb_path": str(tmp_path / "chest_trim.glb"),
                "export_normals": False,
            },
        )
        assert chest_ext["selected_face_count"] > 0
        assert chest_ext["protected_breach_count"] == 0

        # 3. Geodesic seed radius on parallel disconnected cylinders (zero leakage!)
        cyl_glb = _make_parallel_cylinders_glb(tmp_path / "cyls.glb")
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(cyl_glb), "merge_vertices": False})
        cut_geo = {
            "selection_mode": "geodesic_seed_radius",
            "seed_points": [[-0.20, -0.12, 0.0]],
            "geodesic_radius_ratio": 0.45,
        }
        geo_prev = bridge.execute_tool("preview_region_selection", {"cut_spec": cut_geo})
        assert geo_prev["selected_face_count"] > 0
        # Right cylinder faces must stay on base (not leak across air gap)
        assert geo_prev["base_face_count"] >= 40

        # 4. Connected component picker on parallel cylinders
        cut_cc = {
            "selection_mode": "connected_component",
            "seed_points": [[0.20, 0.0, 0.0]],
        }
        cc_prev = bridge.execute_tool("preview_region_selection", {"cut_spec": cut_cc})
        assert cc_prev["selected_face_count"] > 0
        assert cc_prev["base_face_count"] > 0

        # 5. Analyze component interface (pedestal vs neck + floater audit + boundary density)
        ped_glb = _make_synthetic_pedestal_head_glb(tmp_path / "ped_head.glb")
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(ped_glb), "merge_vertices": False})
        audit = bridge.execute_tool("analyze_component_interface", {"num_z_bins": 20})
        assert audit["detected_pedestal"] is True
        assert audit["component_count"] == 5
        assert audit["micro_speck_count"] >= 1
        assert audit["inspect_detail_count"] >= 1
        assert audit["interface_boundary_metrics"]["boundary_vertex_count"] > 4
    finally:
        bridge.disconnect(graceful=True)
