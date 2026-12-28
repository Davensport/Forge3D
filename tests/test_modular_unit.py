"""Tier 1 unit & offscreen UI tests for Universal Modular Generation, Identification & Library."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.components.identifier import identify_asset_components
from forge3d.components.library import ComponentLibraryManager
from forge3d.components.modular_reconstructor import allocate_modular_triangle_budgets
from forge3d.components.schemas import (
    ArticulationSpec,
    AssemblyGraph,
    ComponentMaterialProfile,
    DetectedComponentCandidate,
    LibraryComponentMetadata,
)
from forge3d.core.models import AssetCategory
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.presets import get_preset
from forge3d.tools.registry import build_default_tool_registry


def test_modular_tool_registry_schemas() -> None:
    reg = build_default_tool_registry()
    for name in (
        "reconstruct_wheeled_assembly",
        "reconstruct_workbench_assembly",
        "reconstruct_weapon_assembly",
        "reconstruct_stacked_prop_assembly",
        "build_reused_wheel_secondary_assembly",
        "export_exploded_or_posed_preview",
    ):
        assert name in reg._tools
        tdef = reg.get(name)
        assert tdef is not None
        validated = reg.validate_call(
            name,
            {
                "source_glb_path": "a.glb",
                "output_glb_path": "b.glb",
            }
            if "reconstruct_" in name
            else (
                {"wheel_glb_path": "w.glb", "output_glb_path": "out.glb"}
                if name == "build_reused_wheel_secondary_assembly"
                else {"input_glb_path": "in.glb", "output_glb_path": "out.glb"}
            ),
        )
        assert isinstance(validated, dict)


def test_new_material_presets_exist_both_styles() -> None:
    for style in ("realistic", "stylized"):
        for pid in ("glass_transparent", "liquid_colored", "gemstone_faceted", "emissive_flame"):
            p = get_preset(pid, style_mode=style)
            assert p.preset_id == pid
            assert p.metallic_base == 0.0


def test_triangle_budget_allocation_never_multiplies() -> None:
    cands = [
        DetectedComponentCandidate(candidate_key="body", name="Body", role_tag="cargo_body", suggested_method="mesh_extraction"),
        DetectedComponentCandidate(candidate_key="wl", name="WL", role_tag="wheel", suggested_method="procedural_parametric"),
        DetectedComponentCandidate(candidate_key="wr", name="WR", role_tag="wheel", suggested_method="symmetric_instance"),
        DetectedComponentCandidate(candidate_key="ax", name="Axle", role_tag="axle", suggested_method="geometric_fit"),
    ]
    budgets = allocate_modular_triangle_budgets(cands, 40000)
    assert budgets["wr"] == 0  # symmetric instance adds zero unique tris
    assert sum(budgets.values()) <= 40500
    assert budgets["body"] > budgets["wl"] > budgets["ax"]


def test_identifier_synthetic_elongated_weapon_and_compact_prop(tmp_path: Path) -> None:
    # Synthetic elongated sword in glTF Y-up
    blade = trimesh.creation.box(extents=[0.12, 1.30, 0.04])
    blade.apply_translation([0.0, 0.35, 0.0])
    guard = trimesh.creation.box(extents=[0.52, 0.08, 0.08])
    guard.apply_translation([0.0, -0.34, 0.0])
    grip = trimesh.creation.box(extents=[0.06, 0.42, 0.05])
    grip.apply_translation([0.0, -0.59, 0.0])
    pommel = trimesh.creation.box(extents=[0.12, 0.12, 0.08])
    pommel.apply_translation([0.0, -0.84, 0.0])
    sword = trimesh.util.concatenate([blade, guard, grip, pommel])
    sp = tmp_path / "syn_weapon.glb"
    sword.export(str(sp))

    rep_w = identify_asset_components(sp)
    assert rep_w.detected_archetype == "elongated_weapon"
    assert rep_w.recommended_mode == "hybrid"
    keys = {c.candidate_key for c in rep_w.candidates}
    assert {"blade", "crossguard", "grip", "pommel", "gemstone"}.issubset(keys)

    # Compact cube should recommend standard mode
    cube = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    cp = tmp_path / "syn_cube.glb"
    cube.export(str(cp))
    rep_c = identify_asset_components(cp)
    assert rep_c.detected_archetype == "compact_static_prop"
    assert rep_c.recommended_mode == "standard"


def test_identifier_user_override_provenance_preserved(tmp_path: Path) -> None:
    cube = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    cp = tmp_path / "ov_cube.glb"
    cube.export(str(cp))
    rep = identify_asset_components(
        cp,
        user_overrides=[
            {
                "candidate_key": "custom_latch",
                "name": "Custom Latch",
                "role_tag": "latch",
                "confidence": 1.0,
                "provenance": "user_defined",
            }
        ],
    )
    matched = [c for c in rep.candidates if c.candidate_key == "custom_latch"]
    assert len(matched) == 1
    assert matched[0].provenance == "user_defined"


def test_component_library_save_integrity_export_and_immutable_reuse(tmp_path: Path) -> None:
    lib_dir = tmp_path / "lib"
    proj_dir = tmp_path / "proj"
    mesh_src = tmp_path / "wheel_src.glb"
    trimesh.creation.cylinder(radius=0.4, height=0.1, sections=24).export(str(mesh_src))

    lib = ComponentLibraryManager(lib_dir)
    meta = lib.save_component(
        mesh_src,
        LibraryComponentMetadata(
            name="Spoked Test Wheel",
            category=AssetCategory.PROP.value,
            role_tag="wheel",
            provenance="procedural_generated",
            triangle_count=92,
            vertex_count=50,
            compatible_relationships=["rotational_axle"],
            articulation=ArticulationSpec(articulation_type="rotational_axle", wheel_radius=0.4, physics_detachable=True),
        ),
    )
    assert lib.verify_entry_integrity(meta.entry_id)
    orig_sha = meta.source_sha256

    # Export non-overwriting standalone copy
    exp1 = lib.export_component_standalone(meta.entry_id, tmp_path / "exp" / "wheel.glb")
    exp2 = lib.export_component_standalone(meta.entry_id, tmp_path / "exp" / "wheel.glb")
    assert exp1.exists() and exp2.exists() and exp1 != exp2

    # Instantiate into isolated project & mutate project copy -> library remains unchanged
    proj = ProjectManager.create(proj_dir, "ReuseTest", AssetCategory.PROP)
    graph = AssemblyGraph(name="ReuseTest", asset_category=AssetCategory.PROP.value)
    node = lib.instantiate_into_project(
        meta.entry_id,
        proj,
        graph,
        material_override=ComponentMaterialProfile(material_kind="wood"),
    )
    assert node.identification_provenance == "library_reused"
    assert node.library_source_id == meta.entry_id
    proj_copy = proj.root_dir / node.active_mesh_rel_path
    proj_copy.write_bytes(b"mutated_project_copy")
    assert lib.verify_entry_integrity(meta.entry_id)
    assert compute_file_sha256(lib.resolve_mesh_path(meta.entry_id)) == orig_sha
    proj.close()


@pytest.mark.ui
def test_modular_ui_controls_offscreen(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from forge3d.config.settings import AppSettings
    from forge3d.ui.pages.asset_library_page import AssetLibraryPage
    from forge3d.ui.widgets.components_panel import ComponentsPanel
    from forge3d.ui.widgets.workflow_panel import WorkflowPanel

    app = QApplication.instance() or QApplication([])
    settings = AppSettings()
    wp = WorkflowPanel(settings)
    assert wp.gen_mode_combo.count() == 5
    assert wp.gen_mode_combo.findData("autonomous_component_first") >= 0
    assert wp.chk_preserve_orig.isChecked()
    assert wp.btn_open_components is not None

    cp = ComponentsPanel(settings)
    assert cp.auto_detect_btn is not None
    assert cp.explode_slider is not None
    assert cp.articulate_slider is not None
    assert cp.save_lib_btn is not None
    assert cp.replace_lib_btn is not None
    assert cp.strategy_combo.count() == 6
    assert cp.regen_comp_btn is not None
    assert cp.rollback_comp_btn is not None
    assert cp.compare_ba_btn is not None
    assert cp.mat_kind_combo.count() >= 10

    lp = AssetLibraryPage(settings)
    assert lp.tabs.count() == 2
    assert lp.comp_table.columnCount() == 7
    app.processEvents()


def test_fidelity_validation_catches_texture_loss_and_passes_preserved(tmp_path: Path) -> None:
    from forge3d.components.fidelity_validator import evaluate_modular_fidelity

    a = tmp_path / "orig.glb"
    b = tmp_path / "der.glb"
    trimesh.creation.box(extents=[1.0, 1.0, 1.0]).export(str(a))
    trimesh.creation.box(extents=[1.02, 1.0, 1.0]).export(str(b))

    rep = evaluate_modular_fidelity(
        a,
        b,
        reconstruction_profile="fidelity_hybrid",
        blender_report={"preserved_original_triangles": 12, "geometry_retention_pct": 100.0},
        target_triangle_budget=100,
    )
    # Synthetic box lacks UV0 -> fidelity_hybrid flags missing TEXCOORD_0 for rollback!
    assert rep.status == "regression_detected"
    assert rep.should_rollback is True
    assert any("TEXCOORD_0" in r for r in rep.regression_reasons)

    # Draft primitive profile allows untextured prototype without triggering rollback
    rep_draft = evaluate_modular_fidelity(a, b, reconstruction_profile="draft_primitive", target_triangle_budget=100)
    assert rep_draft.should_rollback is False
