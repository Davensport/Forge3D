"""D13 Wave 1 Unit & Regression Tests: PBR mesh loading, component ownership, VLM image scaling, profiles & candidate ranking."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.components.assembly_graph import (
    resolve_component_for_glb_node,
    resolve_component_glb_nodes,
)
from forge3d.components.schemas import AssemblyGraph, ComponentNode
from forge3d.core.models import GenerationQualityPreset
from forge3d.generation.candidate_evaluator import evaluate_and_rank_candidates
from forge3d.generation.schemas import GenerationParams, QUALITY_PRESETS
from forge3d.pipeline.asset_workflow import AssetWorkflowConfig
from forge3d.viewport.mesh_loader import load_model_file
from forge3d.vision.backends.llamacpp_backend import _encode_image_data_uri


def test_quality_presets_four_tiers_and_backward_compat() -> None:
    for tier in (
        GenerationQualityPreset.DRAFT,
        GenerationQualityPreset.STANDARD,
        GenerationQualityPreset.BALANCED,
        GenerationQualityPreset.HIGH,
        GenerationQualityPreset.MAXIMUM,
    ):
        assert tier in QUALITY_PRESETS
        cfg = QUALITY_PRESETS[tier]
        assert cfg["num_inference_steps"] >= 5
        assert cfg["octree_resolution"] >= 128

    # Draft < Standard <= High <= Maximum progression on octree resolution
    assert QUALITY_PRESETS[GenerationQualityPreset.DRAFT]["octree_resolution"] < QUALITY_PRESETS[GenerationQualityPreset.STANDARD]["octree_resolution"]
    assert QUALITY_PRESETS[GenerationQualityPreset.STANDARD]["octree_resolution"] <= QUALITY_PRESETS[GenerationQualityPreset.HIGH]["octree_resolution"]
    assert QUALITY_PRESETS[GenerationQualityPreset.HIGH]["octree_resolution"] <= QUALITY_PRESETS[GenerationQualityPreset.MAXIMUM]["octree_resolution"]

    # GenerationParams supports octree up to 768 & steps up to 120
    gp = GenerationParams(octree_resolution=640, num_inference_steps=100, input_resolution=768)
    assert gp.octree_resolution == 640
    assert gp.num_inference_steps == 100
    assert gp.input_resolution == 768

    # AssetWorkflowConfig round-trips all D13 fields cleanly
    wcfg = AssetWorkflowConfig(
        quality_preset=GenerationQualityPreset.MAXIMUM,
        num_inference_steps=75,
        octree_resolution=640,
        guidance_scale=5.5,
        candidate_count=3,
        keep_all_candidates=True,
        source_triangle_budget=250000,
        target_triangles=60000,
        use_flashvdm_decoder=False,
        mvadapter_steps=30,
    )
    rt = AssetWorkflowConfig.model_validate_json(wcfg.model_dump_json())
    assert rt.octree_resolution == 640
    assert rt.num_inference_steps == 75
    assert rt.candidate_count == 3
    assert rt.source_triangle_budget == 250000
    assert rt.mvadapter_steps == 30


def test_resolve_component_glb_nodes_explicit_and_legacy() -> None:
    # Legacy assembly without glb_node_names (mirrors Test_U02 asm_0b1b48424eac.json)
    g_legacy = AssemblyGraph(
        assembly_id="asm_legacy",
        name="LegacyProp",
        root_component_id="c_base",
        nodes={
            "c_base": ComponentNode(component_id="c_base", name="Base Support", role_tag="base"),
            "c_upper": ComponentNode(
                component_id="c_upper",
                name="Upper Body",
                role_tag="upper_body",
                parent_component_id="c_base",
            ),
        },
    )
    avail = ["Test_U02_Base_Support", "Test_U02_Upper_Body"]
    assert resolve_component_glb_nodes(g_legacy, "c_base", avail, include_descendants=False) == {"Test_U02_Base_Support"}
    assert resolve_component_glb_nodes(g_legacy, "c_upper", avail, include_descendants=False) == {"Test_U02_Upper_Body"}
    assert resolve_component_glb_nodes(g_legacy, "c_base", avail, include_descendants=True) == set(avail)
    assert resolve_component_for_glb_node(g_legacy, "Test_U02_Upper_Body", avail) == "c_upper"

    # Explicit glb_node_names takes precedence over fuzzy name matching
    g_exp = AssemblyGraph(
        assembly_id="asm_exp",
        name="ExplicitProp",
        root_component_id="c1",
        nodes={
            "c1": ComponentNode(component_id="c1", name="Main Body", glb_node_names=["Mesh_A"]),
            "c2": ComponentNode(component_id="c2", name="Handle", glb_node_names=["Mesh_B_01", "Mesh_B_02"]),
        },
    )
    assert resolve_component_glb_nodes(g_exp, "c2", ["Mesh_A", "Mesh_B_01", "Mesh_B_02"]) == {"Mesh_B_01", "Mesh_B_02"}
    assert resolve_component_for_glb_node(g_exp, "Mesh_B_02", ["Mesh_A", "Mesh_B_01", "Mesh_B_02"]) == "c2"


def test_encode_image_data_uri_downscales_without_mutating_source(tmp_path: Path) -> None:
    src = tmp_path / "large_ref.png"
    img = Image.new("RGBA", (2048, 1536), (180, 110, 60, 255))
    img.save(src)
    orig_bytes = src.read_bytes()

    uri = _encode_image_data_uri(src, max_dim=768)
    assert uri.startswith("data:image/png;base64,")
    decoded = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as out_im:
        assert max(out_im.size) == 768
        assert out_im.size == (768, 576)
        assert out_im.mode == "RGB"

    # Original file on disk MUST remain untouched
    assert src.read_bytes() == orig_bytes


def test_load_model_file_extracts_unique_vs_rendered_triangles_and_uvs(tmp_path: Path) -> None:
    import json
    import struct

    # Build a synthetic textured GLB and patch its JSON chunk so two nodes genuinely share mesh[0] (Blender instancing style)
    box = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float32)
    uv[:, 0] = np.clip(box.vertices[:, 0] + 0.5, 0.0, 1.0)
    uv[:, 1] = np.clip(box.vertices[:, 1] + 0.5, 0.0, 1.0)
    tex = Image.new("RGB", (64, 64), (180, 90, 40))
    mat = trimesh.visual.material.PBRMaterial(name="WoodMat", baseColorTexture=tex)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)

    sc = trimesh.Scene()
    sc.add_geometry(box, geom_name="SharedBox", node_name="Part_Left")
    raw = sc.export(file_type="glb")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen :]
    gltf["nodes"].append({"name": "Part_Right", "mesh": 0, "translation": [1.0, 0.0, 0.0]})
    gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)
    jbytes = json.dumps(gltf).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total_len = 12 + 8 + len(jbytes) + len(bin_chunk)
    glb_p = tmp_path / "instanced.glb"
    glb_p.write_bytes(struct.pack("<4sII", b"glTF", 2, total_len) + struct.pack("<II", len(jbytes), jtype) + jbytes + bin_chunk)

    loaded = load_model_file(glb_p)
    assert len(loaded.submeshes) == 2
    assert loaded.stats.triangle_count == 2 * len(box.faces)
    assert loaded.stats.unique_triangle_count == len(box.faces)
    for sm in loaded.submeshes:
        assert sm.texcoords is not None
        assert sm.tangents is not None
        assert sm.base_color_image is not None
        assert sm.base_color_image.shape[2] == 4


def test_evaluate_and_rank_candidates_deterministic(tmp_path: Path) -> None:
    clean_box = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    noisy_v = clean_box.vertices.copy()
    rng = np.random.default_rng(7)
    noisy_v += rng.normal(0.0, 0.02, size=noisy_v.shape)
    noisy_box = trimesh.Trimesh(vertices=noisy_v, faces=clean_box.faces)

    # Candidate with huge floating stray fragment should lose on topology_score
    floater = trimesh.creation.box(extents=(0.3, 0.3, 0.3))
    floater.apply_translation([2.0, 0.0, 0.0])
    bad_mesh = trimesh.util.concatenate([clean_box, floater])

    p_good = tmp_path / "good.glb"
    p_bad = tmp_path / "bad.glb"
    p_noisy = tmp_path / "noisy.glb"
    clean_box.export(p_good)
    bad_mesh.export(p_bad)
    noisy_box.export(p_noisy)

    ranked = evaluate_and_rank_candidates(
        [(0, 42, p_bad), (1, 143, p_good), (2, 244, p_noisy)],
        ref_paths_by_view={},
        work_dir=tmp_path / "eval",
        bridge=None,
    )
    assert len(ranked) == 3
    assert ranked[0].selected is True
    assert ranked[0].rank == 1
    assert ranked[1].selected is False
    assert ranked[0].composite_score >= ranked[1].composite_score >= ranked[2].composite_score
    # Bad mesh with large floating island must score lower topology than clean mesh
    s_good = next(s for s in ranked if s.seed == 143)
    s_bad = next(s for s in ranked if s.seed == 42)
    assert s_good.topology_score > s_bad.topology_score
