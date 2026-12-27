"""Unit tests for R3-C reusable extremity reconstruction schemas, detection & tool allowlist."""

from __future__ import annotations

from pathlib import Path

from forge3d.anatomy.extremity_landmarks import (
    build_extremity_plan,
    make_clawed_creature_foot_digits,
    make_clawed_creature_hand_digits,
    make_human_five_finger_digits,
    select_extremity_strategy,
)
from forge3d.core.models import AssetCategory
from forge3d.tools.registry import build_default_tool_registry


def test_extremity_strategy_routing_and_bypass() -> None:
    h, f, _ = select_extremity_strategy(AssetCategory.CHARACTER)
    assert h == "human_five_finger" and f == "none_bypass"

    h2, f2, _ = select_extremity_strategy(AssetCategory.CREATURE)
    assert h2 == "clawed_creature_hand" and f2 == "clawed_creature_foot"

    for cat in (AssetCategory.PROP, AssetCategory.ARCHITECTURE, AssetCategory.WEAPON_EQUIPMENT):
        hc, fc, reason = select_extremity_strategy(cat)
        assert hc == "none_bypass" and fc == "none_bypass" and "bypassed" in reason.lower()


def test_digit_templates_are_species_appropriate() -> None:
    human = make_human_five_finger_digits(1.0)
    assert len(human) == 5
    assert any(d.is_thumb for d in human)
    assert all(not d.has_claw for d in human)
    # Middle finger should be longest
    lengths = {d.name: d.length_ratio for d in human}
    assert lengths["Middle"] > lengths["Index"] >= lengths["Thumb"]
    assert lengths["Middle"] > lengths["Pinky"]

    drake_hand = make_clawed_creature_hand_digits(1.0)
    assert len(drake_hand) == 4
    assert all(d.has_claw for d in drake_hand)

    drake_foot = make_clawed_creature_foot_digits(1.0)
    assert len(drake_foot) == 3
    assert all(d.has_claw for d in drake_foot)


def test_extremity_detection_on_drake_and_scout_and_chest_bypass() -> None:
    chest_glb = Path(r"H:\Forge3D\Projects\Treasure_Chest_Modular_Master\assemblies\chest_lower_box.glb")
    if chest_glb.exists():
        cp = build_extremity_plan(chest_glb, AssetCategory.PROP, asset_name="Chest")
        assert cp.strategy_kind == "none_bypass" and len(cp.extremities) == 0

    drake_glb = Path(r"H:\Forge3D\Projects\Drake_C2_Master\r3b_v01\proxies\drake_r3b_balanced_85k.glb")
    if drake_glb.exists():
        dp = build_extremity_plan(drake_glb, AssetCategory.CREATURE, asset_name="Drake")
        kinds = {e.kind for e in dp.extremities}
        assert "hand_left" in kinds and "hand_right" in kinds
        assert "foot_left" in kinds and "foot_right" in kinds
        assert all(len(e.digits) == 4 for e in dp.extremities if e.kind.startswith("hand_"))
        assert all(len(e.digits) == 3 for e in dp.extremities if e.kind.startswith("foot_"))

    scout_glb = Path(r"H:\Forge3D\Projects\Scout_Human_Master\exports\phase5a1_v01\Scout_48k_NormalBaked.glb")
    if scout_glb.exists():
        sp = build_extremity_plan(scout_glb, AssetCategory.CHARACTER, asset_name="Scout")
        kinds = {e.kind for e in sp.extremities}
        assert "hand_left" in kinds or "hand_right" in kinds
        assert all(len(e.digits) == 5 for e in sp.extremities if e.kind.startswith("hand_"))


def test_r3c_and_r3d_tool_registry_schemas() -> None:
    reg = build_default_tool_registry()
    for tool_name in (
        "reconstruct_extremities",
        "render_extremity_poses",
        "repair_organic_seam_transition",
        "optimize_regional_topology",
    ):
        assert reg.get(tool_name) is not None
