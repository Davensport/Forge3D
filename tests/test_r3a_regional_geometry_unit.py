"""Tier 1 unit tests for Milestone R3-A universal regional geometry & memory telemetry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from forge3d.components.regional_pipeline import (
    compute_regional_stage_key,
    evaluate_regional_geometry_untextured,
    invalidate_downstream_caches_on_replacement,
)
from forge3d.components.schemas import (
    AnatomicalRiggingReadiness,
    AssemblyGraph,
    ComponentNode,
    RegionCutSpec,
    RegionalGeometryBudget,
)
from forge3d.hardware.memory_telemetry import capture_system_memory_snapshot


def test_memory_telemetry_snapshot_reports_commit_and_rss() -> None:
    snap = capture_system_memory_snapshot(include_pdh=False)
    assert snap["phys_total_mb"] > 1024.0
    assert snap["process_rss_mb"] > 1.0
    assert "commit_used_mb" in snap
    assert "commit_limit_mb" in snap
    assert snap["commit_limit_mb"] >= snap["commit_used_mb"]


def test_mvadapter_stage7_per_view_decode_guard() -> None:
    src = Path(r"d:\Forge3D\src\forge3d\texturing\texture_worker_server.py").read_text(encoding="utf-8")
    assert "stage7_unet_policy" in src
    assert "keep_per_view_vae" in src
    assert "release_before_vae" in src
    assert "latents_dec[vi : vi + 1]" in src
    assert "disable_tiling" in src


def test_universal_regional_schemas_and_strategy_separation() -> None:
    organic = ComponentNode(
        name="Creature Head",
        role_tag="head",
        assembly_mode="seam_merge",
        region_strategy="organic_anatomy",
        region_provenance="project_metadata",
        geometry_budget=RegionalGeometryBudget(target_triangles=35000, priority_weight=2.4),
        rigging_readiness=AnatomicalRiggingReadiness(
            socket_cavity_required=True,
            articulation_type="jaw",
            blendshape_capable_topology_required=True,
            rig_bone_hint="head",
            planned_subcomponents=["left_eye", "right_eye", "upper_eyelids", "lower_eyelids", "jaw"],
        ),
    )
    mech = ComponentNode(
        name="Chest Lock",
        role_tag="lock",
        assembly_mode="rigid_socket",
        region_strategy="hard_surface_mechanical",
        region_provenance="user_configured",
        geometry_budget=RegionalGeometryBudget(target_triangles=2400, priority_weight=1.6),
        rigging_readiness=None,
    )
    assert organic.region_strategy == "organic_anatomy"
    assert organic.rigging_readiness is not None and organic.rigging_readiness.socket_cavity_required is True
    assert mech.region_strategy == "hard_surface_mechanical"
    assert mech.rigging_readiness is None
    assert mech.independent_uv_space is True


def test_untextured_regional_geometry_metrics(tmp_path: Path) -> None:
    hi = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    rng = np.random.default_rng(11)
    hi.vertices += hi.vertex_normals * rng.normal(0.0, 0.015, size=(len(hi.vertices), 1))
    lo = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    p_hi = tmp_path / "hi.glb"
    p_lo = tmp_path / "lo.glb"
    hi.export(str(p_hi))
    lo.export(str(p_lo))

    rep_hi = evaluate_regional_geometry_untextured(p_hi)
    rep_lo = evaluate_regional_geometry_untextured(p_lo, source_normal_var_p90=rep_hi.surface_normal_variation_p90)
    assert rep_hi.triangle_count > rep_lo.triangle_count
    assert rep_hi.watertight is True
    assert rep_hi.non_manifold_edges == 0
    assert rep_hi.surface_detail_laplacian_p90 > 0.0
    assert rep_lo.detail_retention_vs_source_ratio is not None


def test_selective_cache_invalidation_rigid_vs_seam_merge() -> None:
    # 1. Rigid socket (e.g. Chest lock) -> isolates invalidation to replaced component ONLY!
    root_r = ComponentNode(component_id="root", name="Box", role_tag="root_asset", assembly_mode="root", active_sha256="aaa")
    lid_r = ComponentNode(component_id="lid", name="Lid", role_tag="lid", assembly_mode="rigid_socket", active_sha256="bbb")
    lock_r = ComponentNode(
        component_id="lock", name="Lock", role_tag="lock", assembly_mode="rigid_socket",
        independent_uv_space=True, active_sha256="ccc",
    )
    g_rigid = AssemblyGraph(
        name="Chest", asset_category="prop", root_component_id="root",
        nodes={"root": root_r, "lid": lid_r, "lock": lock_r},
    )
    lid_key_before = compute_regional_stage_key(lid_r, parent_sha256="aaa", stage_name="uv_bake")
    inv_r = invalidate_downstream_caches_on_replacement(g_rigid, "lock", "deadbeef1234567890")
    lid_key_after = compute_regional_stage_key(lid_r, parent_sha256="aaa", stage_name="uv_bake")
    assert inv_r["invalidation_scope"] == "component_isolated"
    assert "lock:uv_unwrap" in inv_r["invalidated_stages"]
    assert "lid:uv_unwrap" in inv_r["preserved_stages"]
    assert "root:uv_unwrap" in inv_r["preserved_stages"]
    assert lid_key_before == lid_key_after

    # 2. Seam merge (e.g. Scout/Drake head) -> invalidates merged assembly proxy/UV/bake/projection!
    root_s = ComponentNode(component_id="body", name="Body", role_tag="root_asset", assembly_mode="root", active_sha256="111")
    head_s = ComponentNode(
        component_id="head", name="Head", role_tag="head", assembly_mode="seam_merge",
        active_sha256="222", cut_spec=RegionCutSpec(selection_mode="oriented_plane"),
    )
    g_seam = AssemblyGraph(
        name="Char", asset_category="character", root_component_id="body",
        merged_cache_rel_path="old.glb", merged_cache_sha256="oldsha",
        nodes={"body": root_s, "head": head_s},
    )
    k_before = compute_regional_stage_key(head_s, parent_sha256="111", stage_name="seam_merge")
    head_s.active_sha256 = "333"
    inv_s = invalidate_downstream_caches_on_replacement(g_seam, "head", "333")
    k_after = compute_regional_stage_key(head_s, parent_sha256="111", stage_name="seam_merge")
    assert inv_s["invalidation_scope"] == "merged_assembly"
    assert "assembly:regional_fusion" in inv_s["invalidated_stages"]
    assert g_seam.merged_cache_rel_path is None
    assert k_before != k_after
