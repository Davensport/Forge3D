"""Tier 1 rapid unit tests for Phase 5A.1 (archival, config isolation, xatlas UV, registry, cache, glTF)."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
from pathlib import Path

import numpy as np
import trimesh

from forge3d.config.settings import AppSettings, get_app_data_dir, is_isolated_config_dir
from forge3d.core.models import AssetCategory
from forge3d.project.archival import promote_project_to_permanent
from forge3d.project.manager import ProjectManager
from forge3d.texturing.baking import analyze_invalidation, compute_stage_cache_key
from forge3d.texturing.godot_smoke import verify_baked_glb_structural
from forge3d.texturing.schemas import (
    BakeConfig,
    FeatureProtectionZone,
    Phase5A1AssetManifest,
    ProxyConfig,
    UvConfig,
)
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas
from forge3d.tools.registry import build_default_tool_registry


def test_config_dir_isolation_and_godot_setting(tmp_path: Path) -> None:
    assert is_isolated_config_dir() is True
    cfg_dir = get_app_data_dir()
    assert "Forge3D" not in str(cfg_dir) or "pytest" in str(cfg_dir).lower() or "forge3d_test_config" in str(cfg_dir).lower()
    fake_godot = tmp_path / "godot.exe"
    fake_godot.write_text("stub", encoding="utf-8")
    s = AppSettings(godot_executable=str(fake_godot), default_texture_resolution=4096)
    assert s.resolve_godot_executable() == fake_godot
    assert AppSettings(godot_executable="").resolve_godot_executable() is None


def test_promote_project_relocates_external_files_and_rewrites_paths(tmp_path: Path) -> None:
    src_parent = tmp_path / "scratch_projects"
    ext_dir = tmp_path / "ext_work"
    dst_parent = tmp_path / "permanent"
    ext_dir.mkdir(parents=True)

    pm = ProjectManager.create(src_parent, "TempAsset", asset_category=AssetCategory.PROP)
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    raw_glb = pm.generated_raw_meshes_dir / "base.glb"
    mesh.export(str(raw_glb))
    ext_glb = ext_dir / "external_part.glb"
    mesh.export(str(ext_glb))

    # Write an assembly JSON referencing the external file by absolute path
    asm_path = pm.assemblies_dir / "asm_test.json"
    asm_payload = {
        "schema_version": 1,
        "assembly_id": "asm_test",
        "name": "TempAsset",
        "asset_category": "prop",
        "root_component_id": "comp_root",
        "original_source_rel_path": str(raw_glb),
        "nodes": {
            "comp_root": {
                "component_id": "comp_root",
                "name": "Root",
                "role_tag": "root_asset",
                "assembly_mode": "root",
                "raw_mesh_rel_path": str(raw_glb),
                "active_mesh_rel_path": str(ext_glb),
            }
        },
        "sockets": {},
    }
    asm_path.write_text(json.dumps(asm_payload), encoding="utf-8")
    pm.db.upsert_assembly(
        {
            "id": "asm_test",
            "name": "TempAsset",
            "asset_category": "prop",
            "root_component_id": "comp_root",
            "active_variants_json": "{}",
            "merged_cache_path": "",
            "merged_cache_sha256": "",
            "graph_json_path": str(asm_path),
        }
    )
    pm.close()

    # Create a tiny synthetic ref PNG
    from PIL import Image

    ref_png = tmp_path / "front.png"
    Image.new("RGBA", (64, 64), (100, 140, 180, 255)).save(str(ref_png))

    rep = promote_project_to_permanent(
        source_project_dir=src_parent / "TempAsset",
        dest_parent_dir=dst_parent,
        project_name="PermanentAsset",
        extra_global_refs={"front": ref_png},
        extra_component_refs={"comp_root": {"front": ref_png}},
    )
    assert rep.reopen_verified is True
    assert rep.all_assets_resolved is True
    assert rep.unresolved_external_refs == []
    assert rep.lingering_temp_markers == []
    assert len(rep.external_files_relocated) == 1
    assert len(rep.global_refs_copied) == 1
    assert len(rep.component_refs_copied) == 1
    assert Path(rep.manifest_path).exists()


def test_xatlas_mit_license_and_multinode_unwrap_audit(tmp_path: Path) -> None:
    meta = md.metadata("xatlas")
    lic = str(meta.get("License") or meta.get("License-Expression") or "")
    assert "MIT" in lic

    # Two independent rigid meshes preserving scene graph & socket transform
    m1 = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    m2 = trimesh.creation.box(extents=[0.4, 0.3, 0.2])
    scene = trimesh.Scene()
    scene.add_geometry(m1, node_name="Body", geom_name="Body")
    tf = np.eye(4)
    tf[:3, 3] = [0.6, 0.1, 0.0]
    scene.add_geometry(m2, node_name="Attachment", geom_name="Attachment", transform=tf)
    src = tmp_path / "rig.glb"
    scene.export(str(src), file_type="glb")

    cfg = UvConfig(uv_method="xatlas", resolution=1024, padding_px=4, overlap_raster_size=512)
    res = unwrap_proxy_with_xatlas(src, tmp_path / "uv_out", cfg)
    assert res.uv_method_used == "xatlas"
    assert res.roundtrip_verified is True
    assert res.any_overlaps is False
    assert res.total_degenerate_uv_triangles == 0
    assert res.mean_packing_efficiency_pct > 5.0
    assert len(res.objects) == 2
    for om in res.objects:
        assert om.uv_layout_png_path and Path(om.uv_layout_png_path).exists()
        assert om.texel_density_median > 0.0

    struct = verify_baked_glb_structural(res.output_glb_path, expected_components=["Body", "Attachment"])
    assert struct["structural_glb_ok"] is True
    assert struct["has_texcoord_0"] is True
    assert struct["has_normal"] is True


def test_tool_registry_has_phase5a1_tools() -> None:
    reg = build_default_tool_registry()
    for name in (
        "generate_decimated_proxy",
        "unwrap_proxy_smart_uv",
        "bake_high_to_low_maps",
        "render_texture_proof_views",
    ):
        td = reg.get(name)
        assert td is not None and td.implemented_in_phase1 is True
    validated = reg.validate_call(
        "generate_decimated_proxy",
        {"source_glb_path": "a.glb", "output_glb_path": "b.glb", "target_triangles": 50000},
    )
    assert validated["target_triangles"] == 50000
    reg.validate_call(
        "render_texture_proof_views",
        {"glb_path": "a.glb", "output_dir": "out", "mode": "normal_ao"},
    )


def test_cache_key_and_honest_invalidation() -> None:
    p = ProxyConfig(target_triangles=70000, feature_protection_zones=[FeatureProtectionZone(label="head", bounds_min=[-1, -1, 0], bounds_max=[1, 1, 1])])
    u = UvConfig(resolution=2048)
    b = BakeConfig(resolution=2048)
    k1 = compute_stage_cache_key("abc", p, u, b)
    k2 = compute_stage_cache_key("abc", p, u, BakeConfig(resolution=4096))
    assert k1.combined_key != k2.combined_key

    prev_merged = Phase5A1AssetManifest(
        asset_name="Drake",
        master_glb_path="m.glb",
        master_sha256="aaa",
        assembly_mode="single_or_merged",
        component_hashes={"body": "1", "head": "2"},
    )
    inv_merged = analyze_invalidation(
        prev_merged,
        current_master_sha256="bbb",
        current_component_hashes={"body": "1", "head": "9"},
        current_assembly_mode="single_or_merged",
    )
    assert inv_merged.full_atlas_invalidation is True
    assert inv_merged.preserved_components == []

    prev_rigid = Phase5A1AssetManifest(
        asset_name="Chest",
        master_glb_path="c.glb",
        master_sha256="aaa",
        assembly_mode="modular_rigid",
        component_hashes={"box": "1", "lid": "2", "lock": "3"},
    )
    inv_rigid = analyze_invalidation(
        prev_rigid,
        current_master_sha256="bbb",
        current_component_hashes={"box": "1", "lid": "2", "lock": "9"},
        current_assembly_mode="modular_rigid",
    )
    assert inv_rigid.full_atlas_invalidation is False
    assert inv_rigid.invalidated_components == ["lock"]
    assert inv_rigid.preserved_components == ["box", "lid"]
