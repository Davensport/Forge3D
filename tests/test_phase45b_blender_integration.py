"""Tier 2 real Blender 5.2 integration tests for Milestone 4.5B assembly operations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components import (
    AssemblyBlenderSyncManager,
    AssemblySafetyReport,
    AssemblyService,
    ComponentNode,
    ComponentWorkspaceManager,
    FitPreviewRecord,
    verify_modular_glb_export,
)
from forge3d.core.models import BlenderMode
from forge3d.inspection.geometry import inspect_glb_attributes
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256


def _require_blender() -> str:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 executable not found.")
    return installs[0].executable


def _gltf_zup_to_yup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    verts = mesh.vertices.copy()
    x, y, z = verts[:, 0].copy(), verts[:, 1].copy(), verts[:, 2].copy()
    verts[:, 0] = x
    verts[:, 1] = z
    verts[:, 2] = -y
    mesh.vertices = verts
    return mesh


def _make_pedestal_stripped_candidate(path: Path) -> Path:
    """Synthetic candidate with pedestal, side strips, 3 micro-specks, and 1 inspect_detail island."""
    main = trimesh.creation.icosphere(subdivisions=4, radius=0.45)
    main.apply_translation([0.0, 0.0, 0.15])
    pedestal = trimesh.creation.cylinder(radius=0.72, height=0.22, sections=24)
    pedestal.apply_translation([0.0, 0.0, -0.78])
    strip_l = trimesh.creation.box(extents=(0.45, 0.08, 0.10))
    strip_l.apply_translation([-0.68, 0.0, 0.15])
    strip_r = trimesh.creation.box(extents=(0.45, 0.08, 0.10))
    strip_r.apply_translation([0.68, 0.0, 0.15])
    detail = trimesh.creation.icosphere(subdivisions=2, radius=0.14)
    detail.apply_translation([0.36, -0.25, 0.40])
    specks = []
    for ox in (-0.42, 0.0, 0.42):
        sp = trimesh.creation.cone(radius=0.003, height=0.003, sections=3)
        sp.apply_translation([ox, 0.38, 0.50])
        specks.append(sp)
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([main, pedestal, strip_l, strip_r, detail, *specks]))
    comb.export(str(path), file_type="glb")
    return path


def _make_open_ring_cylinder_glb(path: Path, z_min: float, z_max: float, radius: float, sections: int, height_segs: int) -> Path:
    """Create a cylinder with its seam-facing cap removed (open boundary ring at seam)."""
    cyl = trimesh.creation.cylinder(radius=radius, height=(z_max - z_min), sections=sections)
    for _ in range(height_segs):
        cyl = cyl.subdivide()
    # Translate to [z_min, z_max]
    cyl.apply_translation([0.0, 0.0, 0.5 * (z_min + z_max)])
    # Remove the flat cap faces facing the seam (z_max if lower body, z_min if upper head)
    is_lower = z_max <= 0.05
    target_z = z_max if is_lower else z_min
    face_centers = cyl.triangles_center
    keep_mask = np.abs(face_centers[:, 2] - target_z) > 1e-3
    open_cyl = cyl.submesh([np.where(keep_mask)[0]], append=True)
    _gltf_zup_to_yup(open_cyl).export(str(path), file_type="glb")
    return path


def _make_chest_base_and_parts(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Synthetic chest base (continuous front wall with lock protrusion), separate lid, and variant lock."""
    chest = trimesh.creation.box(extents=(1.4, 1.0, 0.8))
    chest = chest.subdivide().subdivide()
    lock = trimesh.creation.box(extents=(0.30, 0.14, 0.28))
    lock.apply_translation([0.0, -0.57, 0.0])
    # Single continuous chest mesh with lock protruding from front
    comb = _gltf_zup_to_yup(trimesh.util.concatenate([chest, lock]))
    chest_p = tmp_path / "chest_orig.glb"
    comb.export(str(chest_p), file_type="glb")

    lid = trimesh.creation.box(extents=(1.4, 1.0, 0.24))
    lid.apply_translation([0.0, 0.0, 0.54])
    lid_p = tmp_path / "chest_lid.glb"
    _gltf_zup_to_yup(lid).export(str(lid_p), file_type="glb")

    lock_var = trimesh.creation.cylinder(radius=0.15, height=0.14, sections=16)
    lock_var.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1.0, 0.0, 0.0]))
    lock_var.apply_translation([0.0, -0.58, 0.0])
    lock_var_p = tmp_path / "lock_variant.glb"
    _gltf_zup_to_yup(lock_var).export(str(lock_var_p), file_type="glb")
    return chest_p, lid_p, lock_var_p


@pytest.mark.blender
def test_prepare_component_candidate_blender(tmp_path: Path) -> None:
    exe = _require_blender()
    src_p = _make_pedestal_stripped_candidate(tmp_path / "cand_raw.glb")
    src_sha = compute_file_sha256(src_p)
    out_p = tmp_path / "cand_prepared.glb"
    has_n = bool(inspect_glb_attributes(src_p).get("has_normals", False))

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=35.0)
        res = bridge.execute_tool(
            "prepare_component_candidate",
            {
                "input_glb_path": str(src_p),
                "output_glb_path": str(out_p),
                "prep_spec": {
                    "clip_plane_origin": [0.0, 0.0, -0.50],
                    "clip_plane_normal": [0.0, 0.0, 1.0],
                    "clip_box_center": [0.0, 0.0, 0.15],
                    "clip_box_extents": [1.02, 1.05, 1.25],
                    "remove_micro_specks_only": True,
                    "clean_degenerates": True,
                },
                "export_normals": has_n,
            },
        )
        assert out_p.exists()
        assert compute_file_sha256(src_p) == src_sha  # raw candidate untouched
        assert res["removed_micro_speck_islands"] >= 3
        assert res["after_vertex_count"] < res["before_vertex_count"]
        # Detail island preserved (primary + detail >= 2 components)
        assert res["after_component_count"] >= 2
        assert bool(inspect_glb_attributes(out_p).get("has_normals", False)) == has_n
    finally:
        bridge.disconnect()


@pytest.mark.blender
def test_mode1_rigid_socket_mount_repair_hinge_and_glb_roundtrip(tmp_path: Path) -> None:
    exe = _require_blender()
    chest_p, lid_p, lock_var_p = _make_chest_base_and_parts(tmp_path)
    ext_lock_p = tmp_path / "lock_extracted.glb"
    ext_base_p = tmp_path / "chest_base_repaired.glb"
    asm_glb_p = tmp_path / "chest_modular.glb"

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=35.0)
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(chest_p), "merge_vertices": False})

        ext_res = bridge.execute_tool(
            "extract_component_region",
            {
                "cut_spec": {
                    "selection_mode": "oriented_box",
                    "box_center": [0.0, -0.58, 0.0],
                    "box_extents": [0.38, 0.22, 0.36],
                    "keep_primary_island_only": False,
                },
                "extracted_glb_path": str(ext_lock_p),
                "trimmed_base_glb_path": str(ext_base_p),
                "component_name": "Front_Lock",
                "repair_mount_surface": True,
                "export_normals": False,
            },
        )
        assert ext_lock_p.exists() and ext_base_p.exists()
        assert ext_res["selected_face_count"] > 0
        assert ext_res["mount_surface_repaired"] is True

        # Assemble rigid hierarchy with Socket_lock (0°) & Socket_lid_hinge (posed 60°)
        asm_0 = bridge.execute_tool(
            "assemble_rigid_sockets",
            {
                "root_glb_path": str(ext_base_p),
                "root_name": "TreasureChest",
                "attachments": [
                    {
                        "socket_id": "sock_lock",
                        "socket_name": "lock",
                        "socket_transform": {"position": [0.0, -0.57, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                        "interface_radius": 0.16,
                        "compatibility_tags": ["lock", "prop_hardware"],
                        "attachment_mode": "rigid_socket",
                        "pivot_angle_deg": 0.0,
                        "component_id": "comp_lock",
                        "child_name": "Front_Lock",
                        "role_tag": "lock",
                        "child_glb_path": str(lock_var_p),
                    },
                    {
                        "socket_id": "sock_lid",
                        "socket_name": "lid_hinge",
                        "socket_transform": {"position": [0.0, 0.50, 0.42], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                        "interface_radius": 0.12,
                        "compatibility_tags": ["lid"],
                        "attachment_mode": "rigid_socket",
                        "pivot_angle_deg": 60.0,
                        "pivot_axis": [1.0, 0.0, 0.0],
                        "component_id": "comp_lid",
                        "child_name": "Chest_Lid",
                        "role_tag": "lid",
                        "child_glb_path": str(lid_p),
                    },
                ],
                "collection_name": "Forge3D_Assembly",
                "output_glb_path": str(asm_glb_p),
                "export_normals": False,
            },
        )
        assert asm_glb_p.exists()
        assert "Socket_lock" in asm_0["sockets"]
        assert "Socket_lid_hinge" in asm_0["sockets"]
        assert len(asm_0["clearance_reports"]) == 2

        # Structural modular GLB verification
        ver = verify_modular_glb_export(
            asm_glb_p,
            expected_socket_names=["lock", "lid_hinge"],
            expected_component_names=["Front_Lock", "Chest_Lid"],
            godot_exe_available=False,
        )
        assert ver["structural_godot_compatible"] is True
        assert ver["socket_count"] == 2
        assert ver["transforms_finite"] is True

        # Re-import round-trip check in Blender
        bridge.execute_tool("reset_scene", {})
        imp = bridge.execute_tool("import_model", {"path": str(asm_glb_p), "merge_vertices": False})
        stats = imp.get("stats") or imp
        assert int(stats.get("vertex_count", 0)) > 0

        # Live sync conflict check via AssemblyBlenderSyncManager
        sync = AssemblyBlenderSyncManager(collection_name="Forge3D_Assembly")
        push1 = sync.push_assembled_glb(bridge, asm_glb_p)
        assert push1["synced"] is True
        snap_ok = sync.check_status(bridge)
        assert snap_ok.state == "in_sync"
    finally:
        bridge.disconnect()


@pytest.mark.blender
def test_mode2_localized_collar_seam_and_safety_rejection(tmp_path: Path) -> None:
    exe = _require_blender()
    host_p = _make_open_ring_cylinder_glb(tmp_path / "lower_body.glb", z_min=-0.80, z_max=0.0, radius=0.25, sections=16, height_segs=1)
    cand_p = _make_open_ring_cylinder_glb(tmp_path / "upper_head.glb", z_min=0.02, z_max=0.65, radius=0.25, sections=48, height_segs=1)
    out_p = tmp_path / "seam_merged.glb"
    prot = [{"label": "lower_protected", "min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, -0.35]}]

    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(exe, mode=BlenderMode.BACKGROUND, startup_timeout=35.0)
        res = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(host_p),
                "candidate_glb_path": str(cand_p),
                "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
                "collar_width_frac": 0.04,
                "taubin_iterations": 2,
                "protected_aabbs": prot,
                "expected_scale_range": [0.3, 3.0],
                "output_glb_path": str(out_p),
                "export_normals": False,
                "component_label": "synth_head",
            },
        )
        rep = AssemblySafetyReport.model_validate(res["safety_report"])
        chk = {c.name: c for c in rep.checks}
        assert len(rep.checks) == 13
        assert chk["new_open_boundaries"].status == "passed"
        assert chk["non_manifold_geometry"].status == "passed"
        assert chk["protected_region_displacement"].status == "passed"
        assert chk["outside_band_invariance"].status == "passed"
        assert chk["attachment_scale_and_alignment"].status == "passed"
        assert rep.collar_width_frac_used <= 0.08
        assert out_p.exists()

        # Deliberate oversized scale MUST fail safety gate and be blocked by AssemblyService
        bad_p = tmp_path / "seam_bad_scale.glb"
        bad_res = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(host_p),
                "candidate_glb_path": str(cand_p),
                "fit_transform": {"position": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "scale": [8.0, 8.0, 8.0]},
                "collar_width_frac": 0.04,
                "taubin_iterations": 1,
                "protected_aabbs": prot,
                "expected_scale_range": [0.3, 3.0],
                "output_glb_path": str(bad_p),
                "export_normals": False,
                "component_label": "bad_head",
            },
        )
        bad_rep = AssemblySafetyReport.model_validate(bad_res["safety_report"])
        assert bad_rep.overall_passed is False
        bad_chk = {c.name: c for c in bad_rep.checks}
        assert bad_chk["attachment_scale_and_alignment"].status == "failed"

        proj = ProjectManager.create(tmp_path / "ProjGate", "ProjGate")
        mgr = ComponentWorkspaceManager(proj)
        g = mgr.init_or_load_assembly(host_p)
        node = ComponentNode(name="Head", role_tag="head", assembly_mode="seam_merge", parent_component_id=g.root_component_id)
        g.nodes[node.component_id] = node
        mgr.save_assembly(g)
        svc = AssemblyService(mgr)
        prev = FitPreviewRecord(component_id=node.component_id, assembly_mode="seam_merge", preview_glb_rel_path=str(bad_p), safety_report=bad_rep)
        with pytest.raises(ValueError, match="failed"):
            svc.accept_seam_preview(g, prev)
    finally:
        bridge.disconnect()
