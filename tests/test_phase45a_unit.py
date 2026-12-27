"""Tier 1 fast unit and offscreen UI smoke tests for Milestone 4.5A Universal Components."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.components import (
    AssemblyGraph,
    AttachmentSocket,
    ComponentNode,
    ComponentWorkspaceManager,
    RegionCutSpec,
    Transform3D,
    assign_dedicated_component_references,
    auto_crop_component_references,
    basis_from_normal,
    blender_aabb_to_gltf,
    blender_point_to_gltf,
    build_cut_spec_gizmo_lines,
    clear_component_references,
    euler_deg_to_quat_xyzw,
    gltf_aabb_to_blender,
    gltf_point_to_blender,
    normal_from_pitch_yaw_deg,
    pitch_yaw_deg_from_normal,
    quat_xyzw_to_euler_deg,
    resolve_effective_component_references,
)
from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory, ReferenceSlotType
from forge3d.inspection.schemas import ReferenceProvenance
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.references.processor import import_reference_file
from forge3d.tools.registry import build_default_tool_registry
from forge3d.ui.main_window import MainWindow
from forge3d.vision.prompts import CATEGORY_CHECKLISTS


def _write_test_glb(path: Path, extents: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Path:
    mesh = trimesh.creation.box(extents=extents)
    mesh.export(str(path), file_type="glb")
    return path


def test_universal_schemas_have_no_character_hardcoded_fields() -> None:
    forbidden = {"head", "neck", "face", "torso", "human", "character", "eyelid", "hand", "finger"}
    for cls in (ComponentNode, AttachmentSocket, AssemblyGraph, RegionCutSpec, Transform3D):
        for fname in cls.model_fields:
            tokens = set(fname.lower().split("_"))
            assert not (tokens & forbidden), f"Character-specific field '{fname}' found on {cls.__name__}"

    # Verify the same core schema works uniformly across non-character and character roles
    roles = [
        ("human_head", "seam_merge"),
        ("creature_head", "seam_merge"),
        ("front_lock", "rigid_socket"),
        ("door_leaf", "rigid_socket"),
        ("weapon_blade", "rigid_socket"),
        ("wheel_front_left", "rigid_socket"),
        ("tree_branch_primary", "seam_merge"),
    ]
    asm = AssemblyGraph(name="UniversalTest", asset_category=AssetCategory.CUSTOM.value)
    for role, mode in roles:
        n = ComponentNode(name=role.title(), role_tag=role, assembly_mode=mode)  # type: ignore[arg-type]
        asm.nodes[n.component_id] = n
    assert len(asm.nodes) == len(roles)


def test_asset_category_extension_and_checklists() -> None:
    # Backwards compatibility: original 4 preserved
    for legacy in ("character", "organic", "precision", "prop"):
        assert AssetCategory(legacy) is not None
    # New universal categories present & covered by >= 8 prompt checklist items
    for cat in AssetCategory:
        assert cat in CATEGORY_CHECKLISTS
        assert len(CATEGORY_CHECKLISTS[cat]) >= 8


def test_coords_round_trip_and_gizmo_builders() -> None:
    pts = [[0.0, 0.0, 0.0], [1.2, -0.5, 0.85], [-0.3, 0.7, -1.1]]
    for p in pts:
        g = blender_point_to_gltf(p)
        b = gltf_point_to_blender(g)
        assert np.allclose(p, b, atol=1e-6)

    bmin, bmax = [-0.5, -0.8, 0.1], [0.5, -0.2, 0.9]
    gmin, gmax = blender_aabb_to_gltf(bmin, bmax)
    bmin2, bmax2 = gltf_aabb_to_blender(gmin, gmax)
    assert np.allclose(bmin, bmin2, atol=1e-6)
    assert np.allclose(bmax, bmax2, atol=1e-6)

    for rx, ry, rz in ((0.0, 0.0, 0.0), (22.0, -10.0, 35.0), (-30.0, 15.0, -120.0)):
        q = euler_deg_to_quat_xyzw(rx, ry, rz)
        e2 = quat_xyzw_to_euler_deg(q)
        assert np.allclose([rx, ry, rz], e2, atol=1e-3)

    n = normal_from_pitch_yaw_deg(25.0, -15.0)
    assert abs(float(np.linalg.norm(n)) - 1.0) < 1e-6
    p2, y2 = pitch_yaw_deg_from_normal(n)
    assert abs(p2 - 25.0) < 1e-3
    assert abs(y2 - (-15.0)) < 1e-3
    u, v, nn = basis_from_normal(n)
    assert abs(float(np.dot(u, v))) < 1e-6
    assert abs(float(np.dot(u, nn))) < 1e-6

    for mode in ("oriented_plane", "oriented_box", "geodesic_seed_radius", "connected_component"):
        spec = RegionCutSpec(
            selection_mode=mode,  # type: ignore[arg-type]
            plane_origin=[0.0, -0.2, 0.7],
            plane_normal=n,
            seed_points=[[0.0, -0.2, 0.7]],
        )
        sock = AttachmentSocket(owner_component_id="comp_root", name="test_mount")
        arr = build_cut_spec_gizmo_lines(spec, scene_diag=2.0, sockets=[sock])
        assert arr.dtype == np.float32
        assert arr.ndim == 2 and arr.shape[1] == 7
        assert len(arr) >= 6


def test_sqlite_persistence_versions_and_texture_independence(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "Projects", "UniversalChest", asset_category=AssetCategory.FURNITURE_PROP)
    src_glb = _write_test_glb(proj.generated_raw_meshes_dir / "base.glb", (1.8, 1.4, 1.2))
    orig_sha = compute_file_sha256(src_glb)
    proj.metadata.active_model_rel_path = str(src_glb.relative_to(proj.root_dir))
    proj.save()

    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(src_glb)
    root_id = graph.root_component_id
    graph.nodes[root_id].texture_set_ids = ["tex_chest_body_v1"]
    graph.nodes[root_id].material_slot_ids = ["mat_wood", "mat_iron"]

    ext_tmp = _write_test_glb(tmp_path / "lock_ext.glb", (0.3, 0.1, 0.3))
    base_tmp = _write_test_glb(tmp_path / "base_trim.glb", (1.8, 1.4, 1.2))
    node, sock = mgr.record_extraction(
        graph,
        component_name="Front Lock",
        role_tag="lock",
        assembly_mode="rigid_socket",
        cut_spec=RegionCutSpec(selection_mode="oriented_box", box_center=[0.0, -0.7, 0.0], box_extents=[0.4, 0.2, 0.4]),
        extracted_glb_path=ext_tmp,
        trimmed_base_glb_path=base_tmp,
        socket_name="front_lock_mount",
        socket_origin_blender=[0.0, -0.7, 0.0],
        socket_normal_blender=[0.0, -1.0, 0.0],
        interface_radius=0.18,
        compatibility_tags=["chest_lock", "hardware_mount"],
    )
    assert node.independent_uv_space is True
    assert sock.attachment_mode == "rigid_socket"

    # Import replacement candidate & swap active — verify root texture_set_ids untouched!
    cand_glb = _write_test_glb(tmp_path / "lock_var.glb", (0.35, 0.12, 0.32))
    cand = mgr.import_external_candidate(graph, node.component_id, cand_glb, label="Ornate Lock Variant")
    ver = mgr.save_component_version(graph, node.component_id, "Before Swap")
    mgr.set_active_candidate(graph, node.component_id, cand.candidate_id)
    assert graph.nodes[root_id].texture_set_ids == ["tex_chest_body_v1"]
    assert graph.nodes[root_id].material_slot_ids == ["mat_wood", "mat_iron"]

    # Reopen saved version & verify integrity
    mgr.reopen_component_version(graph, node.component_id, ver.version_id)
    intact, exp, act = mgr.verify_original_intact(graph)
    assert intact is True and exp == orig_sha and act == orig_sha

    # Verify SQLite WAL tables & future texture_sets CRUD
    proj.db.upsert_texture_set(
        {
            "id": "tex_chest_body_v1",
            "target_id": root_id,
            "uv_method": "existing_uv",
            "high_poly_sha256": orig_sha,
            "resolution": 2048,
        }
    )
    assert len(proj.db.list_assemblies()) == 1
    assert len(proj.db.list_components(graph.assembly_id)) == 2
    assert len(proj.db.list_component_sockets(root_id)) == 1
    assert len(proj.db.list_component_history(node.component_id)) >= 4
    assert len(proj.db.list_texture_sets(root_id)) == 1

    # Close and reopen project cleanly
    proj_dir = proj.root_dir
    proj.close()
    reopened = ProjectManager.open(proj_dir)
    mgr2 = ComponentWorkspaceManager(reopened)
    graph2 = mgr2.init_or_load_assembly()
    assert graph2.assembly_id == graph.assembly_id
    assert node.component_id in graph2.nodes
    assert len(graph2.nodes[node.component_id].candidates) == 2
    assert len(graph2.nodes[node.component_id].versions) >= 2
    reopened.close()


def test_reference_provenance_precedence_and_original_preservation(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "Projects", "RefProvTest", asset_category=AssetCategory.CREATURE)
    src_glb = _write_test_glb(proj.generated_raw_meshes_dir / "creature.glb")
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(src_glb)

    # Full-asset reference
    body_ref = tmp_path / "body_front.png"
    im_body = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    im_body.paste(Image.new("RGBA", (220, 420), (80, 140, 90, 255)), (146, 46))
    im_body.save(body_ref)
    import_reference_file(proj, ReferenceSlotType.FRONT, body_ref)
    import_reference_file(proj, ReferenceSlotType.BACK, body_ref)

    node, _sock = mgr.record_extraction(
        graph,
        component_name="Head",
        role_tag="head",
        assembly_mode="seam_merge",
        cut_spec=RegionCutSpec(selection_mode="oriented_plane", plane_origin=[0.0, 0.0, 0.2]),
        extracted_glb_path=_write_test_glb(tmp_path / "head.glb", (0.4, 0.4, 0.4)),
        trimmed_base_glb_path=_write_test_glb(tmp_path / "body.glb", (1.0, 1.0, 1.0)),
        socket_name="head_mount",
        socket_origin_blender=[0.0, 0.0, 0.2],
        socket_normal_blender=[0.0, 0.0, 1.0],
        interface_radius=0.15,
    )

    crops = auto_crop_component_references(
        mgr, graph, node.component_id, ([-0.3, -0.3, 0.2], [0.3, 0.3, 0.5]), ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    )
    assert len(crops) == 2
    assert all(c.provenance == ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE for c in crops)
    assert all(c.upscaled_warning is True for c in crops)
    eff1, sum1 = resolve_effective_component_references(graph.nodes[node.component_id])
    assert "Auto-Crop Only" in sum1
    assert set(eff1.keys()) == {"front", "back"}

    # Assign dedicated high-res FRONT reference — must strictly override FRONT auto-crop!
    ded_front = tmp_path / "dedicated_front.png"
    Image.new("RGBA", (627, 627), (160, 70, 50, 255)).save(ded_front)
    ded_sha_before = compute_file_sha256(ded_front)
    assign_dedicated_component_references(mgr, graph, node.component_id, {"front": ded_front})

    eff2, sum2 = resolve_effective_component_references(graph.nodes[node.component_id])
    assert "Mixed" in sum2
    assert eff2["front"].provenance == ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE
    assert eff2["front"].upscaled_warning is False
    assert eff2["back"].provenance == ReferenceProvenance.CROPPED_ORIGINAL_REFERENCE
    assert compute_file_sha256(ded_front) == ded_sha_before

    clear_component_references(mgr, graph, node.component_id, slot="back")
    eff3, sum3 = resolve_effective_component_references(graph.nodes[node.component_id])
    assert "Dedicated High-Res" in sum3
    assert list(eff3.keys()) == ["front"]
    proj.close()


def test_tool_registry_validates_phase45a_tools() -> None:
    reg = build_default_tool_registry()
    for name in ("preview_region_selection", "extract_component_region", "analyze_component_interface"):
        td = reg.get(name)
        assert td is not None and td.implemented_in_phase1 is True
    assert reg.validate_call("preview_region_selection", {"cut_spec": {"selection_mode": "oriented_plane"}})
    assert reg.validate_call(
        "extract_component_region",
        {"extracted_glb_path": "a.glb", "trimmed_base_glb_path": "b.glb"},
    )
    assert reg.validate_call("analyze_component_interface", {"num_z_bins": 20})
    with pytest.raises(ValueError):
        reg.validate_call("extract_component_region", {"extracted_glb_path": "a.glb"})


@pytest.mark.ui
def test_components_panel_ui_smoke(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE3D_CONFIG_DIR", str(tmp_path / "cfg"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    settings = AppSettings(
        default_projects_dir=str(tmp_path / "Projects"),
        default_export_dir=str(tmp_path / "Exports"),
        models_dir=str(tmp_path / "Models"),
    )
    win = MainWindow(settings=settings, start_monitor=False)
    qtbot.addWidget(win)

    proj = ProjectManager.create(tmp_path / "Projects", "CompUISmoke", asset_category=AssetCategory.ARCHITECTURE)
    win._set_active_project(proj)
    win.navigate_to("components")
    assert win.right_panel.tabs.currentWidget() is win.right_panel.components_panel

    cp = win.right_panel.components_panel
    for idx in range(cp.selection_mode_combo.count()):
        cp.selection_mode_combo.setCurrentIndex(idx)
        spec = cp.build_cut_spec()
        assert spec.selection_mode in ("oriented_plane", "oriented_box", "geodesic_seed_radius", "connected_component")
        win._on_component_cut_spec_changed(spec)

    cp.prot_below_btn.click()
    assert cp.prot_list.count() == 1
    cp.prot_clear_btn.click()
    assert cp.prot_list.count() == 0

    win.close()
