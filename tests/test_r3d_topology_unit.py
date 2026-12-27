"""Unit tests for R3-D organic transition planning, triangle budgets & accounting."""

from __future__ import annotations

from pathlib import Path

from forge3d.anatomy.topology import (
    compute_full_triangle_accounting,
    compute_regional_protection_zones,
    recommend_triangle_budget,
)
from forge3d.core.models import AssetCategory


def test_triangle_budget_varies_by_category_and_style() -> None:
    hero = recommend_triangle_budget(AssetCategory.CREATURE, intended_use="hero_character")
    prop = recommend_triangle_budget(AssetCategory.PROP, intended_use="prop")
    low = recommend_triangle_budget(AssetCategory.CREATURE, art_style="low_poly", intended_use="low_poly")
    far = recommend_triangle_budget(AssetCategory.CREATURE, intended_use="hero_character", camera_distance="far")

    assert hero.target_total_triangles > prop.target_total_triangles * 3
    assert low.target_total_triangles < hero.target_total_triangles * 0.4
    assert far.target_total_triangles < hero.target_total_triangles * 0.5


def test_protection_zones_and_triangle_accounting_on_real_proxy() -> None:
    drake_glb = Path(r"H:\Forge3D\Projects\Drake_C2_Master\r3b_v01\proxies\drake_r3b_balanced_85k.glb")
    if not drake_glb.exists():
        return
    budget = recommend_triangle_budget(AssetCategory.CREATURE, intended_use="hero_character")
    zones = compute_regional_protection_zones(drake_glb, budget)
    assert len(zones) >= 3
    labels = {z.label for z in zones}
    assert "shoulders_band" in labels and "knees_band" in labels

    acct = compute_full_triangle_accounting(drake_glb)
    assert acct["total_triangles"] > 50000
    assert acct["component_count"] >= 1
