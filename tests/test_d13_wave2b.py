"""Unit tests for D13 Wave 2B: LOD schema, Marigold resolution, edge-normalized detail & D13 validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import trimesh

from forge3d.generation.candidate_evaluator import _compute_mesh_health_and_detail
from forge3d.inspection.d13_validator import run_d13_asset_validation
from forge3d.pipeline.asset_workflow import AssetWorkflowConfig, AssetWorkflowManifest
from forge3d.texturing.desktop_texturing import resolve_marigold_model_dirs
from forge3d.tools.registry import build_default_tool_registry


def _write_clean_uv_glb(path: Path) -> Path:
    m = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    m.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(m.vertices), 2), dtype=np.float32))
    m.export(str(path))
    return path


def _write_duplicate_node_glb(path: Path) -> Path:
    base = path.with_suffix(".tmp.glb")
    _write_clean_uv_glb(base)
    raw = base.read_bytes()
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen :]
    nodes = gltf.get("nodes") or []
    if nodes:
        n0 = dict(nodes[0])
        n0["name"] = "DupPart"
        n1 = dict(nodes[0])
        n1["name"] = "DupPart"
        gltf["nodes"] = [n0, n1]
        if gltf.get("scenes"):
            gltf["scenes"][0]["nodes"] = [0, 1]
    jbytes = json.dumps(gltf).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total = 12 + 8 + len(jbytes) + len(bin_chunk)
    out = struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jbytes), jtype) + jbytes + bin_chunk
    path.write_bytes(out)
    base.unlink(missing_ok=True)
    return path


def test_d13_validator_separates_export_from_visual_and_functional(tmp_path: Path) -> None:
    glb = _write_clean_uv_glb(tmp_path / "clean_box.glb")
    # Valid GLB exports cleanly, yet missing textures & zero isolation diff must be flagged!
    rep = run_d13_asset_validation(
        glb,
        expected_min_texture_res=1024,
        isolation_diffs_pct={"PartA": 0.0},
    )
    assert rep.technical_export_ok is True
    assert rep.visual_quality_status == "passed_with_warnings"
    assert rep.functional_quality_status == "failed"
    assert rep.overall_status == "failed"
    codes = {d.code for d in rep.defects}
    assert ("NO_EMBEDDED_TEXTURES" in codes) or ("LOW_TEXTURE_RES" in codes)
    assert "ISOLATION_NO_VISUAL_CHANGE" in codes


def test_d13_validator_detects_duplicate_nodes(tmp_path: Path) -> None:
    glb = _write_duplicate_node_glb(tmp_path / "dup.glb")
    rep = run_d13_asset_validation(glb, expected_min_texture_res=0)
    assert rep.technical_export_ok is True
    assert "DupPart" in rep.duplicate_node_names
    assert rep.functional_quality_status == "failed"
    assert any(d.code == "DUPLICATE_NODE_NAMES" for d in rep.defects)


def test_candidate_evaluator_edge_normalized_detail_and_seam_aware_manifold(tmp_path: Path) -> None:
    # Unwelded box (simulating xatlas UV seam splits) should report 0 geometric non-manifold edges!
    m = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    unwelded = trimesh.Trimesh(vertices=m.vertices[m.faces].reshape(-1, 3), faces=np.arange(len(m.faces) * 3).reshape(-1, 3), process=False)
    p = tmp_path / "unwelded.glb"
    unwelded.export(str(p))

    hd = _compute_mesh_health_and_detail(p)
    assert hd["ok"] is True
    assert hd["non_manifold_edges"] > 0
    assert hd["geom_non_manifold_edges"] == 0
    assert hd["geom_disconnected_islands"] == 1
    assert hd["laplacian_detail_edge_normalized"] > 0.0


def test_generate_mesh_lods_registry_schema() -> None:
    reg = build_default_tool_registry()
    validated = reg.validate_call(
        "generate_mesh_lods",
        {
            "input_glb_path": "a.glb",
            "output_dir": "lods",
            "asset_name": "NeutralProp",
            "lod_ratios": [1.0, 0.5, 0.25],
            "preserve_uv_seams": True,
        },
    )
    assert validated["asset_name"] == "NeutralProp"
    assert validated["lod_ratios"] == [1.0, 0.5, 0.25]


def test_workflow_config_and_marigold_dir_resolution(tmp_path: Path) -> None:
    cfg = AssetWorkflowConfig(
        asset_name="Neutral",
        export_source_highres=True,
        generate_lods=True,
        enable_marigold_delight=True,
        enable_marigold_appearance=True,
    )
    man = AssetWorkflowManifest(run_id="r1", project_root=str(tmp_path), config=cfg)
    assert man.config.generate_lods is True
    assert man.config.enable_marigold_delight is True
    assert man.lod_outputs == []

    lt = tmp_path / "prs-eth" / "marigold-iid-lighting-v1-1"
    ap = tmp_path / "prs-eth" / "marigold-iid-appearance-v1-1"
    lt.mkdir(parents=True)
    ap.mkdir(parents=True)
    (lt / "model_index.json").write_text("{}", encoding="utf-8")
    (ap / "model_index.json").write_text("{}", encoding="utf-8")
    found = resolve_marigold_model_dirs(tmp_path)
    assert set(found.keys()) == {"lighting", "appearance"}
