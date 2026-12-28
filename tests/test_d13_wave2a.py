"""Unit tests for D13 Wave 2A: universal semantic planner, capability schemas & linked motion."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from forge3d.components.schemas import (
    ArticulationSpec,
    ComponentDetectionReport,
    ComponentMaterialProfile,
    JointConstraintSpec,
    LinkedMotionDriver,
    UniversalComponentSpec,
)
from forge3d.components.universal_planner import build_validated_universal_plan
from forge3d.tools.registry import build_default_tool_registry


def _make_synthetic_frame_scaffold(glb_path: Path) -> Path:
    """Create a neutral multi-part scaffold mesh (cylinder base, two posts, gable roof, shaft, +X crank)."""
    parts = []
    # Hollow-ish cylindrical lower base with uniform wall rings (matching real dense AI meshes)
    outer = trimesh.creation.annulus(r_min=0.38, r_max=0.52, height=0.68, sections=48)
    outer = outer.subdivide_to_size(max_edge=0.10)
    outer.apply_translation([0.0, 0.0, 0.34])
    parts.append(outer)
    # Two vertical support posts
    for sx in (-0.47, 0.47):
        post = trimesh.creation.box(extents=[0.11, 0.11, 1.35])
        post.apply_translation([sx, 0.0, 0.675])
        parts.append(post)
    # Gabled upper canopy box approximation
    roof = trimesh.creation.box(extents=[1.25, 1.15, 0.48])
    roof.apply_translation([0.0, 0.0, 1.56])
    parts.append(roof)
    # Horizontal shaft
    shaft = trimesh.creation.cylinder(radius=0.06, height=1.08, sections=16)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))
    shaft.apply_translation([0.0, 0.0, 1.05])
    parts.append(shaft)
    # Outboard crank on +X side
    crank = trimesh.creation.box(extents=[0.24, 0.05, 0.22])
    crank.apply_translation([0.66, 0.0, 0.96])
    parts.append(crank)

    combined = trimesh.util.concatenate(parts)
    # Convert Blender Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y)
    verts = combined.vertices.copy()
    gverts = np.empty_like(verts)
    gverts[:, 0] = verts[:, 0]
    gverts[:, 1] = verts[:, 2]
    gverts[:, 2] = -verts[:, 1]
    combined.vertices = gverts
    combined.export(str(glb_path))
    return glb_path


def _make_single_mass_prop(glb_path: Path) -> Path:
    m = trimesh.creation.box(extents=[0.8, 0.4, 0.45])
    m.export(str(glb_path))
    return glb_path


def test_universal_planner_promotes_and_validates_structure(tmp_path: Path) -> None:
    glb = _make_synthetic_frame_scaffold(tmp_path / "neutral_obj.glb")
    det = ComponentDetectionReport(source_mesh_path=str(glb), detected_archetype="compact_static_prop")
    vlm = {
        "object_class": "covered hoisting frame",
        "components": [
            {"name": "stone basin", "role": "base", "capability_family": "hollow_container", "material": "stone", "hollow_interior": True, "region_norm": [0.1, 0.9, 0.1, 0.9, 0.0, 0.40], "observed": "observed", "confidence": 0.92},
            {"name": "timber posts", "role": "frame", "capability_family": "timber_framework", "material": "wood", "region_norm": [0.05, 0.95, 0.35, 0.65, 0.0, 0.78], "observed": "observed", "confidence": 0.90},
            {"name": "pitched canopy", "role": "roof", "capability_family": "pitched_roof_or_canopy", "material": "wood", "region_norm": [0.0, 1.0, 0.0, 1.0, 0.68, 1.0], "observed": "observed", "confidence": 0.91},
            {"name": "winding axle", "role": "shaft", "capability_family": "rotating_shaft_assembly", "material": "wood", "region_norm": [0.1, 0.9, 0.4, 0.6, 0.50, 0.68], "observed": "observed", "confidence": 0.85},
            {"name": "side crank", "role": "crank", "capability_family": "pivoting_crank_or_handle", "material": "forged_iron", "region_norm": [0.80, 1.0, 0.4, 0.6, 0.45, 0.68], "observed": "observed", "confidence": 0.82},
            {"name": "hanging pail", "role": "bucket", "capability_family": "suspended_container", "material": "wood", "hollow_interior": True, "region_norm": [0.35, 0.65, 0.35, 0.65, 0.30, 0.52], "observed": "observed", "confidence": 0.88},
            {"name": "tether rope", "role": "rope", "capability_family": "flexible_connector", "material": "rope", "region_norm": [0.45, 0.55, 0.45, 0.55, 0.42, 0.62], "observed": "observed", "confidence": 0.80},
            {"name": "iron brackets", "role": "fasteners", "capability_family": "fasteners", "material": "forged_iron", "repeated": True, "count": 4, "region_norm": [0.1, 0.9, 0.4, 0.6, 0.2, 0.7], "observed": "inferred", "confidence": 0.65},
            # Ghost hallucinated component outside real scaffold should get downgraded
            {"name": "phantom antenna", "role": "unknown", "capability_family": "extract_and_repair", "material": "brushed_steel", "region_norm": [0.99, 1.0, 0.99, 1.0, 0.99, 1.0], "observed": "observed", "confidence": 0.90},
        ],
        "functional_openings": [
            {"name": "basin_top", "region_norm": [0.2, 0.8, 0.2, 0.8, 0.25, 0.40], "orientation": "+Z", "is_hollow_interior": True, "confidence": 0.9},
        ],
    }

    res = build_validated_universal_plan(glb, vlm, det, construction_detail="detailed", target_triangles=70000)
    assert res["promoted"] is True
    specs: list[UniversalComponentSpec] = res["universal_components"]
    by_cap = {s.capability_family: s for s in specs}

    assert by_cap["hollow_container"].hollow_interior is True
    assert by_cap["hollow_container"].measured_params["inner_radius"] < by_cap["hollow_container"].measured_params["outer_radius"]
    assert by_cap["pivoting_crank_or_handle"].measured_params["side_sign_x"] == 1.0
    # Rope stays vertical under frame, NOT spinning sideways under shaft!
    assert by_cap["flexible_connector"].parent_key == by_cap["timber_framework"].key
    # Shaft is driver so child crank rotates coaxially
    assert by_cap["pivoting_crank_or_handle"].parent_key == by_cap["rotating_shaft_assembly"].key

    drivers: list[LinkedMotionDriver] = res["linked_motion_drivers"]
    assert len(drivers) == 2
    assert {d.driven_motion for d in drivers} == {"translate_z", "scale_length_z"}
    drum_r = by_cap["rotating_shaft_assembly"].measured_params["drum_radius"]
    expected_ratio = (2.0 * math.pi * drum_r) / 360.0
    assert pytest.approx(expected_ratio, rel=1e-3) == drivers[0].ratio

    phantom = next(s for s in specs if s.key == "phantom_antenna")
    assert phantom.confidence <= 0.35
    assert any("phantom_antenna" in w for w in res["warnings"])


def test_universal_planner_preserves_single_mass_static_prop(tmp_path: Path) -> None:
    glb = _make_single_mass_prop(tmp_path / "single_block.glb")
    det = ComponentDetectionReport(source_mesh_path=str(glb), detected_archetype="compact_static_prop")
    res = build_validated_universal_plan(glb, {"components": [{"name": "block", "role": "body"}]}, det)
    assert res["promoted"] is False


def test_tool_registry_validates_universal_reconstruct_tool() -> None:
    reg = build_default_tool_registry()
    params = reg.validate_call(
        "reconstruct_universal_component_assembly",
        {
            "source_glb_path": "a.glb",
            "output_glb_path": "b.glb",
            "asset_name": "NeutralObj",
            "universal_components": [{"key": "base", "name": "Base", "role_tag": "base", "capability_family": "hollow_container"}],
        },
    )
    assert params["asset_name"] == "NeutralObj"
    assert len(params["universal_components"]) == 1


def test_d13_extended_material_kinds_and_articulation_schema() -> None:
    for mk in ("rope", "fabric", "glass", "painted", "organic", "wood", "stone", "forged_iron", "leather"):
        prof = ComponentMaterialProfile(material_kind=mk)  # type: ignore[arg-type]
        assert prof.material_kind == mk
    j = JointConstraintSpec(
        joint_kind="rotating_shaft",
        linked_drivers=[LinkedMotionDriver(driver_component_key="shaft", driven_component_key="bucket", ratio=0.0015)],
    )
    art = ArticulationSpec(articulation_type="rotational_axle", joint_kind="rotating_shaft", linked_drivers=j.linked_drivers)
    assert len(art.linked_drivers) == 1


def test_universal_planner_reclassifies_mislabeled_planar_and_flags_copied_regions(tmp_path: Path) -> None:
    glb = _make_synthetic_frame_scaffold(tmp_path / "neutral_obj2.glb")
    det = ComponentDetectionReport(source_mesh_path=str(glb), detected_archetype="compact_static_prop")
    copied_zn = [0.2, 0.8, 0.2, 0.8, 0.2, 0.5]
    vlm = {
        "object_class": "covered hoisting frame",
        "components": [
            {"name": "stone well base", "role": "structural foundation", "capability_family": "planar_structure", "material": "stone", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "wooden frame", "role": "structural support", "capability_family": "timber_framework", "material": "wood", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "pitched roof", "role": "weather protection", "capability_family": "pitched_roof_or_canopy", "material": "wood", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "horizontal beam", "role": "winding crossbar", "capability_family": "planar_structure", "material": "wood", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "hand crank", "role": "handle", "capability_family": "pivoting_crank_or_handle", "material": "wood", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "bucket", "role": "container", "capability_family": "suspended_container", "material": "wood", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
            {"name": "rope", "role": "connector", "capability_family": "flexible_connector", "material": "rope", "region_norm": copied_zn, "observed": "observed", "confidence": 0.9},
        ],
    }

    res = build_validated_universal_plan(glb, vlm, det, construction_detail="detailed", target_triangles=70000)
    assert res["promoted"] is True
    by_key = {s.key: s for s in res["universal_components"]}

    # Geometric & kinematic cross-validation overrides mislabeled planar_structure!
    assert by_key["stone_well_base"].capability_family == "hollow_container"
    assert by_key["stone_well_base"].hollow_interior is True
    assert by_key["horizontal_beam"].capability_family == "rotating_shaft_assembly"
    assert by_key["hand_crank"].material_kind == "forged_iron"
    assert by_key["hand_crank"].parent_key == "horizontal_beam"
    assert by_key["rope"].parent_key == "wooden_frame"

    # Warnings honestly log copied region_norm + both overrides!
    warns = "\n".join(res["warnings"])
    assert "identical region_norm" in warns
    assert "hollow_container" in warns
    assert "rotating_shaft_assembly" in warns


@pytest.mark.parametrize(
    "obj_class,components",
    [
        (
            "treasure_chest",
            [
                {"name": "wooden chest body", "role": "container", "capability_family": "hollow_container", "material": "wood", "hollow_interior": True},
                {"name": "metal straps", "role": "fasteners", "capability_family": "fasteners", "material": "forged_iron", "repeated": True, "count": 4},
                {"name": "circular handle", "role": "handle", "capability_family": "pivoting_crank_or_handle", "material": "forged_iron"},
            ],
        ),
        (
            "abstract geometric sculpture",
            [
                {"name": "central block", "role": "body", "capability_family": "extract_and_repair", "material": "stone"},
                {"name": "teal cylinder", "role": "accent", "capability_family": "rotating_shaft_assembly", "material": "painted"},
                {"name": "red vertical bar", "role": "pillar", "capability_family": "timber_framework", "material": "painted"},
                {"name": "blue cone", "role": "cap", "capability_family": "pivoting_crank_or_handle", "material": "painted"},
            ],
        ),
        (
            "figurine",
            [
                {"name": "head", "role": "head", "capability_family": "extract_and_repair", "material": "organic"},
                {"name": "vest", "role": "torso", "capability_family": "extract_and_repair", "material": "fabric"},
                {"name": "belt", "role": "strap", "capability_family": "fasteners", "material": "leather"},
                {"name": "boots", "role": "feet", "capability_family": "extract_and_repair", "material": "leather"},
            ],
        ),
    ],
)
def test_universal_planner_preserves_unfamiliar_non_frame_assets(tmp_path: Path, obj_class: str, components: list[dict]) -> None:
    glb = _make_synthetic_frame_scaffold(tmp_path / f"{obj_class.replace(' ', '_')}.glb")
    det = ComponentDetectionReport(source_mesh_path=str(glb), detected_archetype="compact_static_prop")
    res = build_validated_universal_plan(glb, {"object_class": obj_class, "components": components}, det)
    assert res["promoted"] is False
