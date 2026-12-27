"""Tier 1 unit tests for R1 texturing, AO policy, stylized presets, auto-zones, DIS flow, eyes, hands & R2 interface."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from forge3d.hardware.gpu_manager import GpuResourceManager, VramSnapshot
from forge3d.texturing.ai_worker_interface import (
    DelightRequest,
    DelightResponse,
    IsolatedTextureWorkerSpec,
    TextureAiBackendAdapter,
)
from forge3d.texturing.eye_geometry import (
    ProceduralEyeConfig,
    analyze_eye_sockets,
    analyze_hand_geometry,
    attach_procedural_eyes_to_glb,
    generate_eye_textures,
)
from forge3d.texturing.materials import apply_ao_policy, auto_infer_material_zones, synthesize_pbr_maps
from forge3d.texturing.presets import STYLIZED_PBR_PRESETS, UNIVERSAL_PBR_PRESETS, get_preset
from forge3d.texturing.projection import RegistrationResult, register_dis_optical_flow
from forge3d.texturing.schemas import MaterialZoneConfig, StylizedMaterialConfig
from forge3d.texturing.stage_cache import (
    compute_r1_stage_cache_key,
    load_cached_stage_result,
    save_stage_cache_manifest,
)


def test_stylized_vs_realistic_presets() -> None:
    assert set(STYLIZED_PBR_PRESETS.keys()) == set(UNIVERSAL_PBR_PRESETS.keys())
    # Stylized painted metal MUST be matte/low-metallic (prevents black-chrome chest bands!)
    pm_sty = get_preset("painted_metal", style_mode="stylized")
    pm_real = get_preset("painted_metal", style_mode="realistic")
    assert pm_sty.metallic_base <= 0.20
    assert pm_sty.roughness_base >= 0.50
    assert pm_real.metallic_base >= pm_sty.metallic_base
    # Default remains realistic for full backward compatibility
    assert get_preset("leather").roughness_base == UNIVERSAL_PBR_PRESETS["leather"].roughness_base


def test_ao_policy_prevents_double_darkening_on_observed_texels() -> None:
    h, w = 64, 64
    island = np.ones((h, w), dtype=bool)
    ao_raw = np.full((h, w), 0.25, dtype=np.float32)  # very dark socket AO
    prov = np.full((h, w), 1, dtype=np.uint8)  # observed dedicated ref
    prov[:, 32:] = 6  # procedural unseen

    sc = StylizedMaterialConfig(ao_policy="reference_projected", ao_observed_strength=0.18, ao_unseen_strength=0.65, ao_floor=0.60)
    ao_out = apply_ao_policy(ao_raw, prov, island, sc)
    # Observed half lifted strongly (no raccoon-eye double darkening)
    assert float(ao_out[:, :16].mean()) >= 0.80
    # Unseen half retains noticeably stronger grounding occlusion
    assert float(ao_out[:, 48:].mean()) < float(ao_out[:, :16].mean()) - 0.15

    # None & full_baked modes behave exact
    assert float(apply_ao_policy(ao_raw, prov, island, StylizedMaterialConfig(ao_policy="none")).mean()) == pytest.approx(1.0)
    assert float(apply_ao_policy(ao_raw, prov, island, StylizedMaterialConfig(ao_policy="full_baked")).mean()) == pytest.approx(0.25)


def test_auto_infer_material_zones_hard_surface_chest_no_black_chrome() -> None:
    # Synthetic chest-like palette: warm wood planks + matte dark navy bands + bright gold rivets
    h, w = 96, 96
    alb = np.full((h, w, 3), (0.62, 0.42, 0.25), dtype=np.float32)  # wood
    alb[:28, :] = (0.14, 0.20, 0.30)  # dark navy painted metal band
    alb[4:16, 4:16] = (0.86, 0.70, 0.30)  # compact gold rivet
    island = np.ones((h, w), dtype=bool)
    prov = np.full((h, w), 2, dtype=np.uint8)
    sc = StylizedMaterialConfig(style_mode="stylized", asset_hint="hard_surface_prop")

    z_idx, z_cfg = auto_infer_material_zones(alb, island, provenance=prov, style_config=sc, num_clusters=4)
    pbr = synthesize_pbr_maps(alb, island, z_idx, z_cfg, ao_map=np.ones((h, w), dtype=np.float32), provenance=prov)

    # Wood region stays non-metallic & matte
    assert float(pbr["metallic_u8"][60:90, 20:80].mean()) / 255.0 < 0.05
    assert float(pbr["roughness_u8"][60:90, 20:80].mean()) / 255.0 >= 0.52
    # Navy band stays matte painted_metal (NOT chrome metallic >= 0.8!)
    assert float(pbr["metallic_u8"][20:26, 40:80].mean()) / 255.0 < 0.30
    assert float(pbr["roughness_u8"][20:26, 40:80].mean()) / 255.0 >= 0.44


def test_dis_optical_flow_guarded_on_identical_inputs() -> None:
    sz = 128
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    sil = ((xx - 64) ** 2 + (yy - 64) ** 2) < 42 ** 2
    depth = np.where(sil, 2.0 - 0.3 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 500.0), 0.0).astype(np.float32)
    img = np.clip((depth - 1.5) * 200.0, 0, 255).astype(np.uint8)
    rgb = np.stack([img, img, img], axis=2)
    reg = RegistrationResult(
        view_name="front", scale_x=1.0, scale_y=1.0, offset_x=0.0, offset_y=0.0,
        ref_center_xy=(64.0, 64.0), sil_center_xy=(64.0, 64.0),
        iou_before=1.0, iou_after=1.0, ref_size=(sz, sz), sil_size=(sz, sz),
    )
    fdx, fdy, cert = register_dis_optical_flow(rgb, sil, depth, sil, reg, work_res=128, max_flow_px=8.0)
    assert fdx.shape == (sz, sz)
    # Identical synthetic cue should yield near-zero displacement & zero flow outside silhouette
    assert float(np.max(np.abs(fdx[~sil]))) == 0.0
    assert float(np.mean(np.sqrt(fdx[sil] ** 2 + fdy[sil] ** 2))) < 2.0
    assert float(cert.min()) >= 0.0 and float(cert.max()) <= 1.0


def test_procedural_eye_generation_and_attachment(tmp_path: Path) -> None:
    # Build synthetic head box mesh
    host = trimesh.creation.box(extents=[0.4, 0.4, 0.4])
    host_glb = tmp_path / "host.glb"
    host.export(str(host_glb), file_type="glb")

    cfg = ProceduralEyeConfig(
        species_preset="reptilian_slit",
        left_center_bl=[0.08, -0.18, 0.04],
        right_center_bl=[-0.08, -0.18, 0.04],
        radius=0.02,
        texture_size=128,
    )
    tex_maps = generate_eye_textures(cfg, tmp_path / "eye_tex")
    assert all(Path(p).exists() for p in tex_maps.values())
    with Image.open(tex_maps["orm"]) as im:
        orm = np.asarray(im)
        # AO=1.0 (unoccluded), glossy cornea roughness
        assert int(orm[:, :, 0].min()) == 255
        assert int(orm[:, :, 1].mean()) < 40
        assert int(orm[:, :, 2].max()) == 0

    out_glb = tmp_path / "host_with_eyes.glb"
    res = attach_procedural_eyes_to_glb(host_glb, out_glb, cfg, tmp_path / "eye_tex2")
    assert out_glb.exists()
    assert res["eye_nodes"] == ["Eye_Left", "Eye_Right"]
    sc = trimesh.load(str(out_glb), force="scene", process=False)
    assert "Eye_Left" in sc.graph.nodes and "Eye_Right" in sc.graph.nodes


def test_hand_and_eye_socket_diagnostics(tmp_path: Path) -> None:
    # Single solid mitten blob oriented vertically along Y-up (= Blender Z-up) -> fingers_fused == True
    blob = trimesh.creation.capsule(height=0.14, radius=0.035)
    blob.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
    glb = tmp_path / "mitten.glb"
    blob.export(str(glb), file_type="glb")
    diag = analyze_hand_geometry(glb, ([-0.1, -0.1, -0.15], [0.1, 0.1, 0.15]), side="right")
    assert diag.fingers_fused is True
    assert diag.distal_digit_islands <= 2

    # Closed flat box -> human unsuitable_closed_slit
    head = trimesh.creation.box(extents=[0.18, 0.2, 0.18])
    h_glb = tmp_path / "head_flat.glb"
    head.export(str(h_glb), file_type="glb")
    e_diag = analyze_eye_sockets(h_glb, ([-0.08, -0.12, -0.05], [0.08, -0.02, 0.05]), species_hint="human")
    assert e_diag.suitability in ("unsuitable_closed_slit", "marginal_recessed_pocket")


def test_stage_cache_invalidation(tmp_path: Path) -> None:
    f_out = tmp_path / "map.png"
    f_out.write_bytes(b"ok")
    manifest = tmp_path / "cache.json"
    k1 = compute_r1_stage_cache_key(stage_name="tex", inputs_sha256={"a": "1"}, config_dict={"r": 0.5}, algo_version="r1_v1")
    k2 = compute_r1_stage_cache_key(stage_name="tex", inputs_sha256={"a": "1"}, config_dict={"r": 0.6}, algo_version="r1_v1")
    assert k1 != k2
    save_stage_cache_manifest(manifest, k1, {"maps": {"bc": str(f_out)}})
    assert load_cached_stage_result(manifest, k1, required_files_keys=("maps",)) is not None
    assert load_cached_stage_result(manifest, k2, required_files_keys=("maps",)) is None
    f_out.unlink()
    assert load_cached_stage_result(manifest, k1, required_files_keys=("maps",)) is None


class _DummyTextureWorker(TextureAiBackendAdapter):
    def load(self) -> dict:
        self.mark_slot_loaded(measured_vram_mb=4096.0)
        return {"loaded": True}

    def unload(self) -> dict:
        self.mark_slot_unloaded()
        return {"unloaded": True}

    def delight(self, request: DelightRequest) -> DelightResponse:
        return DelightResponse(ok=True, albedo_path=request.output_albedo_path)


def test_r2_ai_worker_interface_coordinates_gpu_manager() -> None:
    mgr = GpuResourceManager(
        reserve_mb=2048.0,
        vram_probe=lambda: VramSnapshot(available=True, used_mb=8000.0, free_mb=8376.0, total_mb=16376.0),
    )
    unloaded_gen = {"called": False}
    mgr.register_unload_hook("generation", lambda: unloaded_gen.__setitem__("called", True))
    mgr.mark_loaded("generation", "hunyuan3d-2mv", estimated_vram_mb=5800.0)

    spec = IsolatedTextureWorkerSpec(
        worker_id="marigold-lighting",
        backend_id="marigold_iid",
        python_executable="python",
        capabilities=["intrinsic_lighting_decomp"],
        estimated_vram_mb=5000.0,
        license_id="OpenRAIL++",
    )
    worker = _DummyTextureWorker(spec, mgr)
    ok, _msg, unloaded = worker.acquire_gpu_slot()
    assert ok is True
    assert "generation" in unloaded
    assert unloaded_gen["called"] is True

    worker.load()
    assert worker.is_loaded is True
    env = worker.offline_worker_env("tok123", 4242)
    assert env["FORGE3D_STRICT_OFFLINE"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    worker.handle_cuda_oom()
    assert worker.is_loaded is False
