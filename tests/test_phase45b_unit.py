"""Tier 1 fast unit & offscreen UI smoke tests for Milestone 4.5B assembly systems."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import trimesh

from forge3d.components import (
    AssemblyBlenderSyncManager,
    AssemblyGraph,
    AssemblySafetyReport,
    AssemblyService,
    AttachmentSocket,
    CandidatePrepSpec,
    ComponentCandidateRecord,
    ComponentNode,
    ComponentWorkspaceManager,
    FitPreviewRecord,
    FitTransformSpec,
    RegionCutSpec,
    SafetyCheckResult,
    Transform3D,
    evaluate_proportion_sanity,
    parse_glb_json_chunk,
    verify_modular_glb_export,
)
from forge3d.components.regional_generator import ComponentGenerationParams, generate_component_candidates
from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.tools.registry import build_default_tool_registry
from forge3d.ui.widgets.components_panel import ComponentsPanel


def _write_glb(path: Path, extents: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Path:
    mesh = trimesh.creation.box(extents=extents)
    mesh.export(str(path), file_type="glb")
    return path


def _write_synthetic_modular_glb(path: Path, gltf_json: dict) -> Path:
    jbytes = json.dumps(gltf_json).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total_len = 12 + 8 + len(jbytes)
    with path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fh.write(struct.pack("<II", len(jbytes), 0x4E4F534A))
        fh.write(jbytes)
    return path


def test_universal_45b_schemas_have_no_character_hardcoded_fields() -> None:
    forbidden = {"head", "neck", "face", "torso", "human", "character", "eyelid", "hand", "finger"}
    allowed_mesh_fields = {"assembled_face_count"}
    for cls in (FitTransformSpec, SafetyCheckResult, AssemblySafetyReport, CandidatePrepSpec, FitPreviewRecord):
        for fname in cls.model_fields:
            if fname in allowed_mesh_fields:
                continue
            tokens = set(fname.lower().split("_"))
            assert not (tokens & forbidden), f"Character-specific field '{fname}' on {cls.__name__}"


def test_proportion_sanity_gate() -> None:
    ok = evaluate_proportion_sanity(1.05, expected_scale_range=(0.4, 2.5))
    assert ok.status == "passed"
    too_small = evaluate_proportion_sanity(0.12, expected_scale_range=(0.4, 2.5))
    assert too_small.status == "failed"
    too_large = evaluate_proportion_sanity(4.2, expected_scale_range=(0.4, 2.5))
    assert too_large.status == "failed"


def test_safety_report_unverified_never_coerced_and_blocks_accept(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "ProjUnv", "ProjUnv")
    raw_glb = _write_glb(proj.generated_raw_meshes_dir / "asset.glb")
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(raw_glb)
    comp = ComponentNode(
        name="Part",
        role_tag="part",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
        raw_mesh_rel_path=str(raw_glb.relative_to(proj.root_dir)),
        active_mesh_rel_path=str(raw_glb.relative_to(proj.root_dir)),
        texture_set_ids=["tex_sibling_1"],
    )
    graph.nodes[comp.component_id] = comp
    mgr.save_assembly(graph)

    svc = AssemblyService(mgr)
    prev_glb = svc.previews_dir / "p1" / "preview.glb"
    prev_glb.parent.mkdir(parents=True, exist_ok=True)
    _write_glb(prev_glb)

    unv_report = AssemblySafetyReport(
        overall_passed=False,
        has_unverified=True,
        checks=[
            SafetyCheckResult(name="new_open_boundaries", status="passed", value=0),
            SafetyCheckResult(name="self_intersections", status="unverified", detail="Skipped due to RAM limit"),
        ],
    )
    prev = FitPreviewRecord(
        component_id=comp.component_id,
        candidate_id="cand_1",
        assembly_mode="seam_merge",
        preview_glb_rel_path=str(prev_glb.relative_to(proj.root_dir)),
        safety_report=unv_report,
    )
    with pytest.raises(ValueError, match="unverified"):
        svc.accept_seam_preview(graph, prev)
    assert graph.assembled_master_rel_path is None
    assert comp.texture_set_ids == ["tex_sibling_1"]

    # Even if a buggy caller flipped overall_passed=True? Wait: accept checks overall_passed;
    # ensure failed checks also block accept.
    fail_report = AssemblySafetyReport(
        overall_passed=False,
        checks=[SafetyCheckResult(name="inverted_normals", status="failed", value=12)],
    )
    prev.safety_report = fail_report
    with pytest.raises(ValueError, match="failed"):
        svc.accept_seam_preview(graph, prev)


def test_transactional_reject_undo_reset_and_detach(tmp_path: Path) -> None:
    proj = ProjectManager.create(tmp_path / "ProjTx", "ProjTx")
    raw_glb = _write_glb(proj.generated_raw_meshes_dir / "body.glb")
    orig_sha = compute_file_sha256(raw_glb)
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(raw_glb)
    sib = ComponentNode(
        name="Armor",
        role_tag="armor",
        assembly_mode="rigid_socket",
        parent_component_id=graph.root_component_id,
        texture_set_ids=["tex_armor_keep"],
    )
    part = ComponentNode(
        name="Handle",
        role_tag="handle",
        assembly_mode="rigid_socket",
        parent_component_id=graph.root_component_id,
        fit_transform=Transform3D(position=[0.1, 0.0, 0.2]),
        fit_history=[Transform3D(position=[0.0, 0.0, 0.0])],
        attached=True,
        assembly_state="assembled",
    )
    graph.nodes[sib.component_id] = sib
    graph.nodes[part.component_id] = part
    mgr.save_assembly(graph)

    svc = AssemblyService(mgr)
    prev = FitPreviewRecord(component_id=part.component_id, assembly_mode="rigid_socket")
    svc.reject_preview(graph, prev, reason="visual_mismatch")
    assert part.assembly_state == "assembled"  # stayed on previous accepted state

    reverted = svc.undo_fit(graph, part.component_id)
    assert reverted is not None and reverted.position == [0.0, 0.0, 0.0]

    svc.reset_fit(graph, part.component_id)
    assert part.fit_transform is not None and part.fit_transform.position == [0.0, 0.0, 0.0]
    assert part.pivot_angle_deg == 0.0

    svc.detach_rigid_socket(graph, part.component_id)
    assert part.attached is False
    assert part.assembly_state == "extracted"
    assert sib.texture_set_ids == ["tex_armor_keep"]
    assert compute_file_sha256(raw_glb) == orig_sha


def test_tool_registry_validates_45b_tools() -> None:
    reg = build_default_tool_registry()
    for tool_name in (
        "prepare_component_candidate",
        "fit_component_to_socket",
        "assemble_rigid_sockets",
        "integrate_component_seam",
        "export_assembly_glb",
    ):
        assert tool_name in reg._tools, f"Missing tool {tool_name}"

    ext_tool = reg.get("extract_component_region")
    assert ext_tool is not None
    assert "repair_mount_surface" in ext_tool.params_model.model_fields


def test_regional_generator_candidate_labels_monotonic(tmp_path: Path) -> None:
    """Fixes 4.5A bug where a second generation run labeled the new candidate 'C1' again."""
    from PIL import Image

    proj = ProjectManager.create(tmp_path / "ProjGen", "ProjGen")
    raw_glb = _write_glb(proj.generated_raw_meshes_dir / "base.glb")
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(raw_glb)
    comp = ComponentNode(
        name="Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=graph.root_component_id,
    )
    # Pre-seed an existing generated_regional C1 candidate
    c1_file = _write_glb(mgr.ensure_component_dirs(comp.component_id)["candidates"] / "c1.glb")
    comp.candidates.append(
        ComponentCandidateRecord(
            component_id=comp.component_id,
            label="Head C1 (s42, 380³)",
            source_type="generated_regional",
            seed=42,
            octree_resolution=380,
            raw_mesh_rel_path=str(c1_file.relative_to(proj.root_dir)),
            raw_sha256=compute_file_sha256(c1_file),
        )
    )
    graph.nodes[comp.component_id] = comp
    mgr.save_assembly(graph)

    # Create a transparent RGBA dedicated ref image with an opaque centered square
    ref_img = tmp_path / "front.png"
    arr = np.zeros((128, 128, 4), dtype=np.uint8)
    arr[24:104, 24:104] = (120, 140, 160, 255)
    Image.fromarray(arr, mode="RGBA").save(ref_img)
    from forge3d.components.regional_refs import assign_dedicated_component_references

    assign_dedicated_component_references(mgr, graph, comp.component_id, {"front": ref_img})

    fake_backend = MagicMock()
    fake_backend.backend_id = "fake_hy3d"
    fake_backend.is_model_loaded.return_value = True
    fake_backend.load_model.return_value = {"load_seconds": 0.1, "peak_vram_mb": 4000.0}

    def _fake_generate(entry, references, params, seed, output_glb_path, event_cb=None):
        _write_glb(Path(output_glb_path))
        return {"duration_seconds": 0.5, "inference_seconds": 0.3, "mesh_extraction_seconds": 0.2, "peak_vram_mb": 4500.0}

    fake_backend.generate_candidate.side_effect = _fake_generate
    fake_entry = MagicMock()
    fake_entry.model_id = "hunyuan3d-2mv"
    fake_entry.display_name = "Hunyuan3D-2mv"
    fake_entry.supports_multiview = True
    fake_entry.supported_views = ["front", "back", "left", "right"]
    fake_entry.estimated_vram_mb = 6000
    fake_gpu = MagicMock()
    fake_gpu.ensure_capacity_for.return_value = (True, "ok", [])

    params = ComponentGenerationParams(seed=108, octree_resolution=380, num_inference_steps=40, candidate_count=1)
    created = generate_component_candidates(
        mgr,
        graph,
        comp.component_id,
        backend=fake_backend,
        model_entry=fake_entry,
        models_dir=tmp_path,
        params=params,
        gpu_manager=fake_gpu,
    )
    assert len(created) == 1
    assert "C2" in created[0].label
    assert "C1" not in created[0].label
    assert "_c2_" in Path(created[0].raw_mesh_rel_path).name


def test_assembly_blender_sync_conflict_and_disconnect(tmp_path: Path) -> None:
    glb = _write_glb(tmp_path / "asm.glb")
    sync = AssemblyBlenderSyncManager()

    # Disconnected
    snap_off = sync.check_status(None)
    assert snap_off.state == "disconnected"
    assert snap_off.blender_connected is False

    bridge = MagicMock()
    bridge.is_connected = True
    bridge.owned_pid = 12345
    bridge.execute_tool.side_effect = [
        {"fingerprint": {"fingerprint": "fp_v1", "object_count": 2, "vertex_count": 100, "face_count": 80}},
        {"fingerprint": "fp_edited", "object_count": 2, "vertex_count": 140, "face_count": 110},
    ]

    r1 = sync.push_assembled_glb(bridge, glb)
    assert r1["synced"] is True
    assert sync.last_synced_fingerprint == "fp_v1"

    # Second push sees edited fingerprint -> blocks silently overwriting
    r2 = sync.push_assembled_glb(bridge, glb)
    assert r2["synced"] is False
    assert r2["conflict"] is True
    assert r2["reason"] == "manual_edits_detected"


def test_verify_modular_glb_export(tmp_path: Path) -> None:
    glb_ok = _write_synthetic_modular_glb(
        tmp_path / "chest_ok.glb",
        {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "meshes": [{"name": "ChestMesh"}],
            "nodes": [
                {"name": "Chest_Root", "children": [1, 2], "mesh": 0},
                {"name": "Socket_lock", "translation": [0.0, 0.0, 0.8], "extras": {"role": "lock"}},
                {"name": "Front_Lock", "translation": [0.0, 0.0, 0.8], "mesh": 0},
            ],
        },
    )
    parsed = parse_glb_json_chunk(glb_ok)
    assert parsed["asset"]["version"] == "2.0"

    rep = verify_modular_glb_export(
        glb_ok,
        expected_socket_names=["lock"],
        expected_component_names=["Front_Lock"],
        godot_exe_available=False,
    )
    assert rep["structural_godot_compatible"] is True
    assert rep["godot_engine_import_tested"] is False
    assert rep["socket_count"] == 1
    assert rep["socket_details"][0]["has_parent"] is True
    assert rep["socket_details"][0]["has_extras"] is True
    assert "NOT yet retopologized" in rep["optimization_note"]

    rep_miss = verify_modular_glb_export(glb_ok, expected_socket_names=["missing_hinge"])
    assert rep_miss["structural_godot_compatible"] is False
    assert "Socket_missing_hinge" in rep_miss["missing_sockets"]


@pytest.mark.ui
def test_components_panel_mode_sync_and_45b_controls(qtbot) -> None:
    """Verifies the 4.5A UI mode mismatch fix and 4.5B Fit & Assemble controls offscreen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    panel = ComponentsPanel(settings=AppSettings())
    qtbot.addWidget(panel)

    graph = AssemblyGraph(name="DrakeTest", asset_category=AssetCategory.CREATURE.value)
    root = ComponentNode(name="Body", role_tag="body", assembly_mode="rigid_socket")
    head = ComponentNode(
        name="Drake Head",
        role_tag="head",
        assembly_mode="seam_merge",
        parent_component_id=root.component_id,
        cut_spec=RegionCutSpec(
            selection_mode="oriented_plane",
            plane_origin=[0.0, -0.45, 0.52],
            plane_normal=[0.0, -0.34, 0.94],
        ),
        assembly_state="fitted_preview",
        last_safety_report=AssemblySafetyReport(
            overall_passed=False,
            has_unverified=True,
            checks=[
                SafetyCheckResult(name="a", status="passed"),
                SafetyCheckResult(name="b", status="unverified"),
            ],
        ),
    )
    lock = ComponentNode(
        name="Front Lock",
        role_tag="lock",
        assembly_mode="rigid_socket",
        parent_component_id=root.component_id,
        pivot_angle_deg=35.0,
        assembly_state="assembled",
    )
    graph.root_component_id = root.component_id
    graph.nodes = {root.component_id: root, head.component_id: head, lock.component_id: lock}
    panel.set_assembly(graph, original_intact=True)

    # Select Drake Head (seam_merge)
    for i in range(panel.tree.topLevelItem(0).childCount()):
        ch = panel.tree.topLevelItem(0).child(i)
        if ch.data(0, 256) == head.component_id:  # Qt.ItemDataRole.UserRole == 256
            panel.tree.setCurrentItem(ch)
            break
    assert panel.comp_name_edit.text() == "Drake Head"
    assert panel.assembly_mode_combo.currentData() == "seam_merge"
    assert abs(panel.pos_z.value() - 0.52) < 1e-3
    assert panel.seam_mode_group.isHidden() is False
    assert panel.rigid_mode_group.isHidden() is True
    assert panel.assembly_state_pill.text() == "Fitted Preview"
    assert "UNVERIFIED" in panel.safety_badge_lbl.text()

    # Select Front Lock (rigid_socket)
    for i in range(panel.tree.topLevelItem(0).childCount()):
        ch = panel.tree.topLevelItem(0).child(i)
        if ch.data(0, 256) == lock.component_id:
            panel.tree.setCurrentItem(ch)
            break
    assert panel.comp_name_edit.text() == "Front Lock"
    assert panel.assembly_mode_combo.currentData() == "rigid_socket"
    assert panel.rigid_mode_group.isHidden() is False
    assert panel.seam_mode_group.isHidden() is True
    assert abs(panel.pivot_spin.value() - 35.0) < 1e-3
    assert panel.assembly_state_pill.text() == "Assembled"
