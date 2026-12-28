"""Tier 1 unit tests for Phase 5A.2 universal projection, delighting, unseen fill, PBR zones & ORM packing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from forge3d.texturing.baking import audit_missed_ray_pixels
from forge3d.texturing.delighting import delight_reference_image, delight_uv_albedo
from forge3d.texturing.materials import apply_zone_edits, classify_material_zones, synthesize_pbr_maps
from forge3d.texturing.presets import get_preset, list_presets
from forge3d.texturing.projection import (
    extract_reference_foreground,
    load_raw_f32_buffer,
    project_multiview_references,
    register_reference_to_render_silhouette,
)
from forge3d.texturing.schemas import (
    FeatureProtectionZone,
    MaterialZoneConfig,
    MaterialZoneSpec,
    PlaneDomain,
    ProjectionConfig,
    ReferenceViewSpec,
)
from forge3d.texturing.unseen_fill import (
    complete_unseen_surfaces,
    compute_texturing_coverage_metrics,
    dilate_into_gutter,
)


def test_universal_pbr_presets_calibrated() -> None:
    presets = list_presets()
    assert len(presets) == 19
    ids = {p.preset_id for p in presets}
    assert {
        "human_skin", "reptilian_scales", "horn_bone", "hair_fur", "leather",
        "cloth_fabric", "wood", "stone_concrete", "ceramic_porcelain", "forged_metal",
        "painted_metal", "polished_metal", "weathered_metal", "glass_eye_wet", "leaves_vegetation",
        "glass_transparent", "liquid_colored", "gemstone_faceted", "emissive_flame",
    } == ids
    # Dielectrics must have metallic=0; bare metals must be metallic>=0.85
    assert get_preset("human_skin").metallic_base == 0.0
    assert get_preset("cloth_fabric").roughness_base >= 0.75
    assert get_preset("glass_eye_wet").roughness_base <= 0.15
    assert get_preset("polished_metal").metallic_base >= 0.9
    assert get_preset("weathered_metal").metallic_base >= 0.8


def test_delighting_reduces_specular_glare_without_washing_pigment() -> None:
    img = np.full((64, 64, 3), (36, 72, 138), dtype=np.uint8)
    # Bright localized white glare spot in center
    cv2.circle(img, (32, 32), 4, (245, 245, 248), -1)
    fg = np.ones((64, 64), dtype=bool)
    out = delight_reference_image(img, fg, specular_strength=0.7)
    # Glare center must darken substantially while outer blue scales stay intact
    assert float(out[32, 32].mean()) < float(img[32, 32].mean()) - 30.0
    assert np.allclose(out[4, 4].astype(np.float32), img[4, 4].astype(np.float32), atol=4.0)

    # Pure uniform cream/ivory surface must NOT be darkened (no local spike)
    cream = np.full((64, 64, 3), (232, 224, 200), dtype=np.uint8)
    cream_out = delight_reference_image(cream, fg, specular_strength=0.8)
    assert np.allclose(cream_out.astype(np.float32), cream.astype(np.float32), atol=2.0)


def test_delight_uv_albedo_crevice_lift_bounded() -> None:
    alb = np.full((32, 32, 3), 0.35, dtype=np.float32)
    obs = np.ones((32, 32), dtype=bool)
    ao = np.ones((32, 32), dtype=np.float32)
    ao[:, :16] = 0.45  # deep crevice
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[:, :, 1] = -1.0
    out = delight_uv_albedo(alb, obs, ao_map=ao, normal_ws=nrm, ao_strength=0.4, directional_strength=0.0)
    # Crevice lifted gently above open area, bounded cleanly
    assert out[10, 4, 0] > out[10, 24, 0] + 0.02
    assert out[10, 4, 0] <= 0.35 + 0.14 * (1.0 - 0.45) + 0.01


def test_synthetic_depth_occlusion_background_and_dedicated_precedence(tmp_path: Path) -> None:
    # 64x64 synthetic UV canvas representing two regions: lower body (z<0.5) & upper head (z>0.5)
    H = W = 64
    pos = np.zeros((H, W, 3), dtype=np.float32)
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    isl = np.ones((H, W), dtype=bool)
    xs = np.linspace(-0.5, 0.5, W, dtype=np.float32)
    zs = np.linspace(1.0, 0.0, H, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pos[:, :, 0] = gx
    pos[:, :, 1] = -0.2  # front surface faces -Y
    pos[:, :, 2] = gz
    nrm[:, :, 1] = -1.0

    # Mark bottom-right quadrant as OCCLUDED behind front surface (y=+0.4 vs depth buffer at y=-0.2)
    pos[32:, 32:, 1] = 0.4

    # Synthetic RGBA global front ref (BLUE on bright white background)
    g_rgba = np.full((64, 64, 4), (255, 255, 255, 0), dtype=np.uint8)
    g_rgba[6:58, 6:58] = (25, 80, 210, 255)
    g_ref_path = tmp_path / "global_front.png"
    Image.fromarray(g_rgba).save(g_ref_path)

    # Synthetic RGBA dedicated head ref (GREEN inside upper half z>0.5)
    d_rgba = np.full((64, 64, 4), (255, 0, 255, 0), dtype=np.uint8)
    d_rgba[6:58, 6:58] = (40, 210, 80, 255)
    d_ref_path = tmp_path / "ded_front.png"
    Image.fromarray(d_rgba).save(d_ref_path)

    def _write_cam(sub: str, center_z: float, ortho: float, depth_val: float) -> dict:
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        res = 64
        sil = np.zeros((res, res, 3), dtype=np.uint8)
        sil[6:58, 6:58] = 255
        sp = d / "silhouette_front.png"
        Image.fromarray(sil).save(sp)

        # Depth buffer stored bottom-left origin just like Blender
        dep = np.zeros((res, res, 4), dtype=np.float32)
        dep[6:58, 6:58, :3] = depth_val
        dep[6:58, 6:58, 3] = 1.0
        dp = d / "depth_front.f32"
        dep.tofile(dp)

        # Camera at (0, -2.0, center_z) looking +Y (camera -Z = +Y, +X = +X, +Y = +Z)
        # mwi maps world (x, y, z) -> cam (x, z - center_z, -(y + 2.0))
        mwi = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -center_z],
            [0.0, -1.0, 0.0, -2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        return {
            "resolution": res,
            "bbox_min": [-0.5, -0.5, 0.0],
            "bbox_max": [0.5, 0.5, 1.0],
            "cameras": {
                "front": {
                    "view_name": "front",
                    "resolution": res,
                    "ortho_scale": ortho,
                    "view_dir_ws": [0.0, -1.0, 0.0],
                    "matrix_world_inv": mwi,
                    "depth_f32_path": str(dp),
                    "silhouette_png_path": str(sp),
                }
            },
        }

    cams = {
        "global": _write_cam("g_cam", 0.5, 1.2, 1.8),
        "head": _write_cam("h_cam", 0.78, 0.6, 1.8),
    }
    pcfg = ProjectionConfig(
        views=[
            ReferenceViewSpec(view_name="front", image_path=str(g_ref_path), priority="global", domain_id="global"),
            ReferenceViewSpec(
                view_name="front",
                image_path=str(d_ref_path),
                priority="dedicated",
                domain_id="head",
                component_domain=PlaneDomain(origin=[0.0, 0.0, 0.55], normal=[0.0, 0.0, 1.0], collar_width=0.06),
            ),
        ],
        silhouette_erode_px=2,
        enable_color_balancing=False,
    )
    res = project_multiview_references(pos, nrm, isl, pcfg, cams, bbox_diag=1.4)
    alb = res["albedo_f32"]
    obs = res["observed_mask"]
    prov = res["provenance"]

    # 1. Occluded bottom-right quadrant MUST be rejected (no bleed-through!)
    assert not obs[48, 48]
    # 2. Visible lower-left quadrant must be global BLUE (no white background bleed!)
    assert obs[48, 18]
    assert alb[48, 18, 2] > 0.65 and alb[48, 18, 0] < 0.25
    assert prov[48, 18] == 2
    # 3. Upper head region must be dedicated GREEN (precedence!)
    assert obs[12, 24]
    assert alb[12, 24, 1] > 0.65 and alb[12, 24, 2] < 0.45
    assert prov[12, 24] == 1


def test_asymmetry_guard_blocks_mirroring_unmatched_armor() -> None:
    H = W = 64
    isl = np.ones((H, W), dtype=bool)
    pos = np.zeros((H, W, 3), dtype=np.float32)
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    nrm[:, :, 1] = -1.0
    xs = np.linspace(-0.5, 0.5, W, dtype=np.float32)
    zs = np.linspace(0.0, 1.0, H, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pos[:, :, 0] = gx
    pos[:, :, 2] = gz

    # Asymmetric copper patch ONLY on left (+X > 0.15) while right (-X < -0.15) is blue scales
    alb = np.full((H, W, 3), (0.12, 0.22, 0.45), dtype=np.float32)
    alb[:, 44:] = (0.76, 0.40, 0.22)  # copper pauldron on +X
    obs = np.ones((H, W), dtype=bool)
    # Create an unseen hole on the right (-X) opposite the copper pauldron
    obs[20:36, 6:18] = False
    prov = np.where(obs, 2, 0).astype(np.uint8)

    out_alb, out_prov, blocked = complete_unseen_surfaces(
        alb, obs, prov, isl, pos, nrm,
        bbox_diag=1.4,
        enable_symmetry_fill=True,
        symmetry_max_lab_de=14.0,
    )
    assert blocked > 0
    # Unseen right-side hole MUST NOT inherit copper from left side!
    assert out_alb[28, 12, 0] < 0.35
    assert out_alb[28, 12, 2] > 0.30
    assert (out_prov == 0).sum() == 0  # 0% unresolved inside UV island


def test_procedural_wood_interior_and_editable_pbr_orm() -> None:
    H = W = 64
    isl = np.ones((H, W), dtype=bool)
    pos = np.zeros((H, W, 3), dtype=np.float32)
    nrm = np.zeros((H, W, 3), dtype=np.float32)
    nrm[:, :, 2] = 1.0
    xs = np.linspace(-0.5, 0.5, W, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, H, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pos[:, :, 0] = gx
    pos[:, :, 1] = gy

    alb = np.full((H, W, 3), (0.45, 0.28, 0.14), dtype=np.float32)
    obs = np.zeros((H, W), dtype=bool)
    obs[:, :32] = True  # left half observed wood, right half unseen interior
    prov = np.where(obs, 2, 0).astype(np.uint8)
    ao = np.full((H, W), 0.85, dtype=np.float32)

    zcfg = MaterialZoneConfig(
        asset_name="test_box",
        default_preset_id="wood",
        zones=[
            MaterialZoneSpec(
                zone_id="metal_band",
                label="Metal Band",
                preset_id="weathered_metal",
                color_prototypes_rgb=[[210, 180, 90]],
                color_tolerance_de=35.0,
                priority=40,
            ),
            MaterialZoneSpec(
                zone_id="interior_wood",
                label="Interior Wood",
                preset_id="wood",
                spatial_bounds=[FeatureProtectionZone(label="inner", bounds_min=[0.0, -1.0, -1.0], bounds_max=[1.0, 1.0, 1.0])],
                require_unseen_only=True,
                unseen_fill_strategy="procedural_wood",
                priority=30,
            ),
        ],
    )
    alb[10:22, 10:22] = (0.82, 0.70, 0.35)  # gold/metal patch on observed exterior

    out_alb, out_prov, _ = complete_unseen_surfaces(
        alb, obs, prov, isl, pos, nrm, bbox_diag=1.4, zone_config=zcfg, ao_map=ao, enable_symmetry_fill=False
    )
    # Right unseen interior must be labeled provenance 6 (procedural_material)
    assert np.all(out_prov[:, 34:] == 6)

    zidx, _ = classify_material_zones(out_alb, isl, pos, nrm, zcfg, ao_map=ao, provenance=out_prov)
    pbr = synthesize_pbr_maps(out_alb, isl, zidx, zcfg, ao_map=ao, provenance=out_prov)
    orm = pbr["orm_rgb"]
    # Verify exact packed ORM channels: R=AO, G=Roughness, B=Metallic
    assert np.array_equal(orm[:, :, 0], pbr["ao_u8"])
    assert np.array_equal(orm[:, :, 1], pbr["roughness_u8"])
    assert np.array_equal(orm[:, :, 2], pbr["metallic_u8"])
    assert int(pbr["metallic_u8"][16, 16]) > 200  # metal band
    assert int(pbr["metallic_u8"][48, 48]) == 0   # interior wood

    # Editable zone override changes ONLY targeted zone
    edited = apply_zone_edits(zcfg, {"metal_band": {"roughness_offset": 0.25, "metallic_override": 0.5}})
    pbr2 = synthesize_pbr_maps(out_alb, isl, zidx, edited, ao_map=ao, provenance=out_prov)
    assert int(pbr2["metallic_u8"][16, 16]) == 128
    assert int(pbr2["roughness_u8"][48, 48]) == int(pbr["roughness_u8"][48, 48])

    cov = compute_texturing_coverage_metrics(isl, isl, out_prov, np.ones((H, W), dtype=np.float32), np.zeros((H, W), dtype=bool))
    assert cov.geometry_bake_coverage_pct == 100.0
    assert cov.reference_direct_observed_pct == 50.0
    assert cov.procedural_fill_pct >= 45.0
    assert cov.unresolved_pct == 0.0

    # Gutter dilation spreads valid edge pixels outward
    small_isl = np.zeros((32, 32), dtype=bool)
    small_isl[10:22, 10:22] = True
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[small_isl] = (180, 90, 40)
    dil = dilate_into_gutter(img, small_isl, padding_px=4)
    assert tuple(dil[8, 15]) == (180, 90, 40)
    assert tuple(dil[2, 2]) == (0, 0, 0)


def test_missed_ray_audit_distinguishes_1px_border_from_interior(tmp_path: Path) -> None:
    isl = np.zeros((64, 64, 3), dtype=np.uint8)
    isl[10:54, 10:54] = 255
    cov = isl.copy()
    cov[10, 10:20] = 0  # 1px boundary quantization miss
    cov[32, 32] = 0     # 1 true interior miss
    ip = tmp_path / "isl.png"
    cp = tmp_path / "cov.png"
    Image.fromarray(isl).save(ip)
    Image.fromarray(cov).save(cp)
    report = audit_missed_ray_pixels(cp, ip, dilation_px=8)
    assert report["missed_pixels_total"] == 11
    assert report["boundary_1px_misses"] == 10
    assert report["interior_misses"] == 1
    assert report["visible_defect_risk"] == "negligible"
