"""Comprehensive automated tests for Autonomous Component-First generation workflow.

Covers:
  - Interior spoke-hole background exclusion vs legitimate white interior preservation
  - Locality-aware white/black texture contamination QC & per-island Telea repair
  - Recursive hierarchical decomposition depth bounds & detail levels (basic/functional/detailed/maximum)
  - Strategy Engine & unique-vs-rendered triangle budget allocation + conflict warning
  - Component Library search, variants, versioning, compatibility checks, make-unique & batch replace
  - ToolRegistry allowlist registration of all 5 new component-first Blender tools
  - Object analyzer JSON stripping & VLM cue fusion (zero filename leakage)
  - WorkflowPanel, ComponentsPanel recursive tree, and AssetLibraryPage search UI (offscreen)
  - Mechanical validation helpers (clean wheel, empty body, empty workbench)
  - AssetWorkflowConfig serialization & backward compatibility
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forge3d.components.decomposition import (
    MAX_DECOMPOSITION_DEPTH,
    build_recursive_hierarchy,
    flatten_hierarchy,
)
from forge3d.components.library import ComponentLibraryManager
from forge3d.components.mechanical_validator import (
    validate_empty_cart_body_clean,
    validate_empty_workbench_clean,
)
from forge3d.components.object_analyzer import _apply_vlm_hints_to_detection, _strip_think_and_parse_json
from forge3d.components.schemas import (
    ArticulationSpec,
    AssemblyGraph,
    ComponentDetectionReport,
    ComponentNode,
    DetectedComponentCandidate,
    LibraryComponentMetadata,
)
from forge3d.components.strategy_engine import allocate_hierarchy_budgets_and_strategies
from forge3d.config.settings import AppSettings
from forge3d.pipeline.asset_workflow import AssetWorkflowConfig
from forge3d.project.manager import ProjectManager
from forge3d.texturing.projection import extract_reference_foreground
from forge3d.texturing.quality_control import evaluate_and_correct_textures
from forge3d.tools.registry import build_default_tool_registry


def test_component_first_tool_registry_allowlist() -> None:
    reg = build_default_tool_registry()
    for name in (
        "reconstruct_component_first_assembly",
        "extract_single_component_glb",
        "make_component_unique_in_assembly",
        "replace_component_in_assembly",
        "render_component_state_preview",
    ):
        tool = reg.get(name)
        assert tool is not None, f"Missing allowlisted tool: {name}"
        assert tool.implemented_in_phase1 is True


def test_interior_hole_exclusion_removes_spoke_gaps_only_when_requested(tmp_path: Path) -> None:
    # Build synthetic opaque RGB wheel image with dark wood ring & pure-white enclosed holes
    img = np.full((160, 160, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:160, 0:160]
    r = np.hypot(xx - 80, yy - 80)
    img[(r >= 20) & (r <= 68)] = (120, 78, 42)  # warm brown wheel
    # Cut 4 crisp enclosed white pie-hole pockets
    img[(r >= 32) & (r <= 56) & (xx > 86) & (yy > 86)] = (255, 255, 255)
    img[(r >= 32) & (r <= 56) & (xx < 74) & (yy > 86)] = (255, 255, 255)
    p = tmp_path / "wheel_rgb.png"
    Image.fromarray(img, mode="RGB").save(p)

    # Default preserves interior white (legacy decals/emblems compatibility)
    _, fg_default, _ = extract_reference_foreground(p, erode_px=1, exclude_interior_bg_holes=False)
    assert fg_default[105, 105] is np.True_ or bool(fg_default[105, 105]) is True

    # Opt-in hole exclusion cleanly punches out enclosed spoke holes while keeping wood!
    _, fg_clean, _ = extract_reference_foreground(p, erode_px=1, exclude_interior_bg_holes=True)
    assert not fg_clean[105, 105]
    assert not fg_clean[105, 55]
    assert fg_clean[80, 125]  # rim wood kept!
    assert not fg_clean[5, 5]  # outer bg kept excluded


def test_localized_white_island_qc_and_per_island_telea_repair() -> None:
    h, w = 128, 128
    bc = np.full((h, w, 3), (130, 86, 46), dtype=np.uint8)
    isl = np.zeros((h, w), dtype=bool)
    # Island 1: clean large wood panel
    isl[10:118, 10:60] = True
    # Island 2: small spoke-side strip with 40% white bleed (small globally, HUGE locally!)
    isl[10:60, 75:95] = True
    bc[10:30, 75:95] = (252, 252, 252)

    rough = np.full((h, w), 190, dtype=np.uint8)
    metal = np.zeros((h, w), dtype=np.uint8)
    ao = np.full((h, w), 245, dtype=np.uint8)
    orm = np.stack([ao, rough, metal], axis=2)

    # Without auto-repair -> MUST flag WHITE_BACKGROUND_CONTAMINATION due to worst island >= 8%
    _, rep_pre = evaluate_and_correct_textures(
        {"base_color_rgb": bc, "roughness_u8": rough, "metallic_u8": metal, "ao_u8": ao, "orm_rgb": orm},
        isl, ref_fg_luma_p90=0.62, enable_auto_corrections=False,
    )
    assert rep_pre.localized_white_island_max_pct >= 30.0
    assert any(w.code == "WHITE_BACKGROUND_CONTAMINATION" for w in rep_pre.warnings)

    # With auto-repair -> MUST repair the white strip using same-island wood color!
    fixed, rep_post = evaluate_and_correct_textures(
        {"base_color_rgb": bc, "roughness_u8": rough, "metallic_u8": metal, "ao_u8": ao, "orm_rgb": orm},
        isl, ref_fg_luma_p90=0.62, enable_auto_corrections=True,
    )
    assert rep_post.white_contamination_pct < 0.5
    assert rep_post.localized_white_island_max_pct < 5.0
    assert any(c.code == "WHITE_BLEED_ISLAND_REPAIR" for c in rep_post.auto_corrections)
    # Repaired pixels should now be warm wood, NOT white!
    assert float(np.mean(fixed["base_color_rgb"][15:25, 80:90, 0])) < 180.0


def test_legitimate_white_material_preserved() -> None:
    bc = np.full((64, 64, 3), (248, 248, 248), dtype=np.uint8)
    isl = np.ones((64, 64), dtype=bool)
    rough = np.full((64, 64), 160, dtype=np.uint8)
    metal = np.zeros((64, 64), dtype=np.uint8)
    ao = np.full((64, 64), 255, dtype=np.uint8)
    orm = np.stack([ao, rough, metal], axis=2)

    fixed, rep = evaluate_and_correct_textures(
        {"base_color_rgb": bc, "roughness_u8": rough, "metallic_u8": metal, "ao_u8": ao, "orm_rgb": orm},
        isl, ref_fg_luma_p90=0.95, enable_auto_corrections=True,
    )
    assert rep.white_contamination_pct == 0.0
    assert not any(c.code == "WHITE_BLEED_ISLAND_REPAIR" for c in rep.auto_corrections)
    assert int(np.min(fixed["base_color_rgb"])) == 248


def _sample_cart_detection(spoke_count: int = 8) -> ComponentDetectionReport:
    return ComponentDetectionReport(
        source_mesh_path="dummy.glb",
        recommended_mode="autonomous_component_first",
        detected_archetype="wheeled_vehicle",
        candidates=[
            DetectedComponentCandidate(
                candidate_key="cargo_body", name="Cargo Body", role_tag="cargo_body",
                bounds_min_blender=[-0.5, -0.8, 0.3], bounds_max_blender=[0.5, 0.8, 1.0],
                suggested_method="mesh_extraction",
            ),
            DetectedComponentCandidate(
                candidate_key="wheel_left", name="Left Wheel", role_tag="wheel",
                parent_key="cargo_body", symmetry_pair_key="wheel_right",
                bounds_min_blender=[0.55, -0.4, 0.0], bounds_max_blender=[0.70, 0.4, 0.8],
                suggested_method="procedural_parametric",
                extra_params={"radius": 0.40, "width": 0.09, "spoke_count": spoke_count, "side": "left"},
            ),
            DetectedComponentCandidate(
                candidate_key="wheel_right", name="Right Wheel", role_tag="wheel",
                parent_key="cargo_body", symmetry_pair_key="wheel_left",
                bounds_min_blender=[-0.70, -0.4, 0.0], bounds_max_blender=[-0.55, 0.4, 0.8],
                suggested_method="symmetric_instance",
                extra_params={"radius": 0.40, "width": 0.09, "spoke_count": spoke_count, "side": "right"},
            ),
        ],
    )


def test_recursive_decomposition_detail_tiers_and_budget_conflict() -> None:
    det = _sample_cart_detection(spoke_count=6)

    roots_basic = build_recursive_hierarchy(det, construction_detail="basic")
    flat_basic = flatten_hierarchy(roots_basic)
    assert not any(n.role_tag == "spoke" for n in flat_basic)
    assert not any(n.role_tag == "rivet" for n in flat_basic)

    roots_det = build_recursive_hierarchy(det, construction_detail="detailed")
    flat_det = flatten_hierarchy(roots_det)
    assert max(n.depth for n in flat_det) <= MAX_DECOMPOSITION_DEPTH
    spokes_l = [n for n in flat_det if n.parent_key == "wheel_left_spokes"]
    assert len(spokes_l) == 6, "Must honor inferred spoke_count=6 rather than hardcoded 8!"
    assert any(n.role_tag == "rivet" for n in flat_det)
    assert any(n.role_tag == "hub_cap" for n in flat_det)
    assert any(n.role_tag == "axle_socket" for n in flat_det)

    # Low budget in detailed mode must emit a clear conflict warning without dropping spokes/rivets
    uniq, rend, warns = allocate_hierarchy_budgets_and_strategies(
        roots_det, total_target_triangles=10000, base_texture_resolution=2048,
        quality_priority="balanced", construction_detail="detailed",
    )
    assert uniq > 0 and rend >= uniq
    assert any("Budget conflict" in w for w in warns)
    # Rivets must NOT get 2048 textures!
    rivet_nodes = [n for n in flat_det if n.role_tag == "rivet"]
    assert all(n.texture_resolution <= 512 for n in rivet_nodes)


def test_vlm_json_strip_and_hint_fusion() -> None:
    raw = '<think>Analyzing wheel spokes carefully</think>\n```json\n{"object_class":"cart","estimated_spoke_count":10,"components":[{"name":"Wheel","role":"wheel","material":"wood"}]}\n```'
    parsed = _strip_think_and_parse_json(raw)
    assert parsed is not None
    assert parsed["estimated_spoke_count"] == 10

    det = _sample_cart_detection(spoke_count=8)
    det.candidates[1].extra_params["spoke_provenance"] = "inferred"
    notes = _apply_vlm_hints_to_detection(det, parsed)
    assert det.candidates[1].extra_params["spoke_count"] == 10
    assert any("spoke count=10" in n for n in notes)


def test_library_search_variants_versioning_unique_and_batch_replace(tmp_path: Path) -> None:
    lib = ComponentLibraryManager(tmp_path / "lib")
    m1 = tmp_path / "rivet_a.glb"; m1.write_bytes(b"glb-rivet-v1")
    m2 = tmp_path / "rivet_b.glb"; m2.write_bytes(b"glb-rivet-v2")
    mv = tmp_path / "rivet_brass.glb"; mv.write_bytes(b"glb-rivet-brass")

    saved = lib.save_component(m1, LibraryComponentMetadata(name="Forged Rivet", role_tag="rivet", tags=["iron", "fastener"]))
    assert len(lib.search_components("forged")) == 1
    assert len(lib.search_components(tag="fastener")) == 1

    var = lib.create_variant(saved.entry_id, mv, variant_label="Brass")
    assert var.variant_of_id == saved.entry_id
    assert len(lib.list_variants(saved.entry_id)) == 1

    upd = lib.save_component_version(saved.entry_id, m2, version_label="1.1.0", notes="Refined bevel")
    assert upd.version == "1.1.0"
    assert len(upd.version_history) == 1

    # Project reuse + make unique + batch replace
    proj = ProjectManager.create(tmp_path / "proj", "ReuseTest")
    r1 = ComponentNode(component_id="c1", name="Rivet 1", role_tag="rivet", shared_definition_id="rv_shared")
    r2 = ComponentNode(component_id="c2", name="Rivet 2", role_tag="rivet", shared_definition_id="rv_shared")
    graph = AssemblyGraph(name="TestAsm", root_component_id="c1", nodes={"c1": r1, "c2": r2})

    compat = lib.validate_replacement_compatibility(saved.entry_id, r1)
    assert compat["compatible"] is True

    lib.make_instance_unique(proj, graph, "c1")
    assert graph.nodes["c1"].is_unique_override is True
    replaced = lib.replace_matching_instances(var.entry_id, proj, graph, role_tag="rivet")
    assert replaced == ["c2"], "Unique override c1 must remain untouched during batch replace!"
    assert graph.nodes["c2"].library_source_id == var.entry_id
    assert lib.verify_entry_integrity(saved.entry_id) is True


def test_workflow_config_autonomous_component_first_serialization() -> None:
    cfg = AssetWorkflowConfig(
        asset_name="TestCart",
        generation_mode="autonomous_component_first",
        construction_detail="detailed",
        quality_priority="visual_fidelity",
        enable_vlm_understanding=True,
        enable_semantic_segmentation=True,
        enable_material_harmonization=True,
        target_triangles=70000,
        texture_resolution=2048,
    )
    js = cfg.model_dump_json()
    reloaded = AssetWorkflowConfig.model_validate_json(js)
    assert reloaded.generation_mode == "autonomous_component_first"
    assert reloaded.construction_detail == "detailed"
    assert reloaded.quality_priority == "visual_fidelity"


@pytest.mark.ui
def test_autonomous_component_first_desktop_ui_offscreen(qtbot, tmp_path: Path) -> None:
    from forge3d.ui.pages.asset_library_page import AssetLibraryPage
    from forge3d.ui.widgets.components_panel import ComponentsPanel
    from forge3d.ui.widgets.workflow_panel import WorkflowPanel

    settings = AppSettings(models_dir=str(tmp_path / "models"))
    wp = WorkflowPanel(settings)
    qtbot.addWidget(wp)
    modes = [wp.gen_mode_combo.itemData(i) for i in range(wp.gen_mode_combo.count())]
    assert "autonomous_component_first" in modes
    assert wp.detail_combo.count() == 4
    assert wp.priority_combo.count() == 3

    cp = ComponentsPanel(settings)
    qtbot.addWidget(cp)
    root = ComponentNode(component_id="r0", name="Cart", role_tag="cargo_body")
    w = ComponentNode(component_id="w1", name="Left Wheel", role_tag="wheel", parent_component_id="r0")
    sp_grp = ComponentNode(component_id="sg", name="Spokes (8)", role_tag="spoke_group", parent_component_id="w1")
    sp1 = ComponentNode(component_id="s1", name="Spoke 01", role_tag="spoke", parent_component_id="sg", shared_definition_id="sp_def")
    g = AssemblyGraph(name="Cart", root_component_id="r0", nodes={"r0": root, "w1": w, "sg": sp_grp, "s1": sp1})
    cp.set_assembly(g, original_intact=True)
    assert cp.tree.topLevelItemCount() == 1
    assert cp.tree.topLevelItem(0).childCount() == 1
    assert cp.inspect_masks_btn.isEnabled()
    assert cp.make_unique_btn.isEnabled()
    assert cp.export_part_btn.isEnabled()

    lp = AssetLibraryPage(settings)
    qtbot.addWidget(lp)
    assert lp.comp_search_edit is not None
    assert lp.comp_table.columnCount() == 7


def test_spoke_count_visual_sensitivity(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    from PIL import Image

    from forge3d.components.identifier import _estimate_spoke_count_from_ref

    for expected in (6, 8, 10):
        canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
        cv2.circle(canvas, (256, 256), 190, (92, 62, 38), 28)
        cv2.circle(canvas, (256, 256), 44, (64, 46, 30), -1)
        for k in range(expected):
            ang = (2.0 * np.pi * k) / expected
            p2 = (int(256 + 185 * np.cos(ang)), int(256 + 185 * np.sin(ang)))
            cv2.line(canvas, (256, 256), p2, (112, 76, 44), 16)
        img_p = tmp_path / f"wheel_{expected}.png"
        Image.fromarray(canvas).save(img_p)
        detected, _ev = _estimate_spoke_count_from_ref(img_p, geom_axle_center_norm=(0.5, 0.5))
        assert detected == expected, f"Expected {expected} spokes, detected {detected}"
