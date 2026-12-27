"""Unit & offscreen UI tests for reference utilization, PBR classification, QC & 3x3 sheet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory
from forge3d.evaluation.inspection_sheet import INSPECTION_SHEET_VIEWS, compose_3x3_inspection_sheet
from forge3d.pipeline.asset_workflow import AssetWorkflowManifest, AssetWorkflowConfig
from forge3d.texturing.ai_fusion import project_mvadapter_views_to_uv
from forge3d.texturing.desktop_texturing import _SLOT_TO_PROJ_VIEW, compute_texturing_cache_key
from forge3d.texturing.materials import _classify_cluster_preset, synthesize_pbr_maps
from forge3d.texturing.presets import get_preset
from forge3d.texturing.projection import (
    extract_reference_foreground,
    register_reference_to_render_silhouette,
)
from forge3d.texturing.quality_control import evaluate_and_correct_textures
from forge3d.texturing.schemas import MaterialZoneConfig, MaterialZoneSpec, StylizedMaterialConfig


def test_border_flood_preserves_white_interior(tmp_path: Path) -> None:
    img = np.full((128, 128, 3), 255, dtype=np.uint8)
    # Dark outer wooden/metal frame surrounding a bright white interior emblem
    img[24:104, 24:104] = (92, 60, 38)
    img[48:80, 48:80] = (254, 254, 254)
    p = tmp_path / "white_interior.png"
    Image.fromarray(img, mode="RGB").save(p)

    _rgb, fg, _er = extract_reference_foreground(p, erode_px=2)
    assert not fg[4, 4], "Outer white border should be keyed as background"
    assert fg[32, 32], "Dark object border should be foreground"
    assert fg[64, 64], "Enclosed white interior detail must NOT be punched out"


def test_auto_orient_90deg_detects_180_flip() -> None:
    # Asymmetric L-shape silhouette: render is upright, ref is rotated 180 deg
    sil = np.zeros((160, 160), dtype=bool)
    sil[30:130, 50:80] = True
    sil[100:130, 50:120] = True
    ref_rot = np.ascontiguousarray(np.rot90(sil, 2))

    reg = register_reference_to_render_silhouette(
        "top",
        ref_rot,
        sil,
        auto_orient_90deg=True,
    )
    assert reg.rotation_deg == 180
    assert reg.iou_after > 0.85


def test_slot_map_includes_top_bottom_and_3q() -> None:
    from forge3d.core.models import ReferenceSlotType

    for s in (
        ReferenceSlotType.FRONT,
        ReferenceSlotType.BACK,
        ReferenceSlotType.LEFT,
        ReferenceSlotType.RIGHT,
        ReferenceSlotType.TOP,
        ReferenceSlotType.BOTTOM,
        ReferenceSlotType.THREE_QUARTER_FRONT,
        ReferenceSlotType.THREE_QUARTER_REAR,
    ):
        assert s in _SLOT_TO_PROJ_VIEW


def test_cache_key_invalidates_on_top_and_bottom_change(tmp_path: Path) -> None:
    mesh = tmp_path / "m.glb"
    mesh.write_bytes(b"glb_dummy_data_12345")
    front = tmp_path / "f.png"
    top = tmp_path / "t.png"
    bot = tmp_path / "b.png"
    front.write_bytes(b"front_v1")
    top.write_bytes(b"top_v1")
    bot.write_bytes(b"bot_v1")

    k1 = compute_texturing_cache_key(
        mesh, mesh, {"front": front, "top": top, "bottom": bot},
        resolution=2048, enable_ai_texturing=True, art_style="stylized_realistic", asset_category=AssetCategory.PROP,
    )
    top.write_bytes(b"top_v2_modified")
    k2 = compute_texturing_cache_key(
        mesh, mesh, {"front": front, "top": top, "bottom": bot},
        resolution=2048, enable_ai_texturing=True, art_style="stylized_realistic", asset_category=AssetCategory.PROP,
    )
    bot.write_bytes(b"bot_v2_modified")
    k3 = compute_texturing_cache_key(
        mesh, mesh, {"front": front, "top": top, "bottom": bot},
        resolution=2048, enable_ai_texturing=True, art_style="stylized_realistic", asset_category=AssetCategory.PROP,
    )
    assert k1 != k2
    assert k2 != k3


def test_pbr_classifier_wood_matte_and_metals_metallic() -> None:
    # Warm golden-tan wood plank (previously misclassified as polished_metal!)
    p_wood, _, _ = _classify_cluster_preset(
        hsv_mean=(32.0, 0.52, 0.64), area_frac=0.18, curv_mean=0.51, luma_std=0.06, asset_hint="hard_surface_prop"
    )
    assert p_wood == "wood"
    wood_pr = get_preset(p_wood, style_mode="stylized")
    assert wood_pr.metallic_base == 0.0
    assert wood_pr.roughness_base >= 0.75

    # Dark forged iron strap / anvil body
    p_iron, _, _ = _classify_cluster_preset(
        hsv_mean=(210.0, 0.08, 0.24), area_frac=0.22, curv_mean=0.50, luma_std=0.05, asset_hint="hard_surface_prop"
    )
    assert p_iron == "forged_metal"
    assert get_preset(p_iron, style_mode="stylized").metallic_base >= 0.75

    # Bright worn/brushed steel face
    p_steel, _, _ = _classify_cluster_preset(
        hsv_mean=(200.0, 0.06, 0.68), area_frac=0.14, curv_mean=0.50, luma_std=0.06, asset_hint="hard_surface_prop"
    )
    assert p_steel == "weathered_metal"
    assert get_preset(p_steel, style_mode="stylized").metallic_base >= 0.75

    # Small bright yellow-gold brass rivet
    p_brass, _, _ = _classify_cluster_preset(
        hsv_mean=(48.0, 0.55, 0.78), area_frac=0.04, curv_mean=0.515, luma_std=0.05, asset_hint="hard_surface_prop"
    )
    assert p_brass == "polished_metal"


def test_dielectric_wood_stays_zero_metallic_after_feather() -> None:
    h, w = 64, 64
    alb = np.full((h, w, 3), (0.62, 0.39, 0.18), dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)
    zidx = np.zeros((h, w), dtype=np.int32)
    zidx[:, 32:] = 1
    zcfg = MaterialZoneConfig(
        asset_name="test_mixed",
        default_preset_id="wood",
        style_config=StylizedMaterialConfig(style_mode="stylized", asset_hint="hard_surface_prop"),
        pbr_boundary_feather_sigma=1.5,
        zones=[
            MaterialZoneSpec(zone_id="z_wood", label="Wood", preset_id="wood", display_color_rgb=[180, 120, 60]),
            MaterialZoneSpec(zone_id="z_iron", label="Iron", preset_id="forged_metal", display_color_rgb=[80, 110, 150]),
        ],
    )
    out = synthesize_pbr_maps(alb, mask, zidx, zcfg, ao_map=np.ones((h, w), dtype=np.float32))
    assert np.all(out["metallic_u8"][:, :26] == 0), "Dielectric wood core must have zero metallic"
    assert float(np.mean(out["roughness_u8"][:, :26]) / 255.0) >= 0.70
    assert float(np.mean(out["metallic_u8"][:, 38:]) / 255.0) >= 0.70


def test_qc_detects_and_autocorrects_glossy_wood_and_flags_white(tmp_path: Path) -> None:
    h, w = 64, 64
    bc = np.full((h, w, 3), (175, 112, 54), dtype=np.uint8)
    bc[:16, :16] = (255, 255, 255)  # flat white contamination (~6.25%)
    rough = np.full((h, w), 60, dtype=np.uint8)   # overly glossy!
    metal = np.full((h, w), 220, dtype=np.uint8)  # wrongly metallic!
    ao = np.full((h, w), 255, dtype=np.uint8)
    orm = np.stack([ao, rough, metal], axis=2)
    mask = np.ones((h, w), dtype=bool)
    prov = np.full((h, w), 2, dtype=np.uint8)

    fixed, rep = evaluate_and_correct_textures(
        {"base_color_rgb": bc, "roughness_u8": rough, "metallic_u8": metal, "ao_u8": ao, "orm_rgb": orm},
        mask,
        prov,
        asset_category="prop",
        supplied_views=["front", "top"],
        projected_views=["front"],
        unused_views=["top (test)"],
        ref_fg_luma_p90=0.72,
        enable_auto_corrections=True,
    )
    codes = {w_i.code for w_i in rep.warnings}
    fix_codes = {c.code for c in rep.auto_corrections}
    assert "WHITE_BACKGROUND_CONTAMINATION" in codes
    assert "UNUSED_SUPPLIED_REFERENCE" in codes
    assert "WOOD_DIELECTRIC_CLAMP" in fix_codes
    assert int(np.max(fixed["metallic_u8"][20:, :])) == 0
    assert int(np.min(fixed["roughness_u8"][20:, :])) >= 168


def test_mvadapter_white_hallucination_suppressed(tmp_path: Path) -> None:
    res = 64
    # Flat pure-white MV-Adapter top view
    mv_top = tmp_path / "mv_top.png"
    Image.fromarray(np.full((res, res, 3), 255, dtype=np.uint8)).save(mv_top)
    depth_p = tmp_path / "depth_top.f32"
    depth = np.zeros((res, res, 4), dtype=np.float32)
    depth[:, :, 0] = 1.0
    depth[:, :, 3] = 1.0
    depth.tofile(depth_p)
    sil_p = tmp_path / "sil_top.png"
    Image.fromarray(np.full((res, res, 3), 255, dtype=np.uint8)).save(sil_p)

    cams = {
        "cameras": {
            "mvadapter_top": {
                "resolution": res,
                "ortho_scale": 2.0,
                "matrix_world_inv": np.eye(4).tolist(),
                "view_dir_ws": [0.0, 0.0, 1.0],
                "depth_f32_path": str(depth_p),
                "silhouette_png_path": str(sil_p),
            }
        }
    }
    pos = np.zeros((32, 32, 3), dtype=np.float32)
    pos[:, :, 2] = -1.0
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[:, :, 2] = 1.0
    mask = np.ones((32, 32), dtype=bool)
    out = project_mvadapter_views_to_uv(
        pos, nrm, mask, {"mvadapter_top": str(mv_top)}, cams,
        bbox_diag=2.0, suppress_white_bg_hallucination=True, ref_fg_luma_p90=0.72,
    )
    assert out["suppressed_white_pct"] > 90.0
    assert out["observed_pct"] == 0.0


def test_compose_3x3_inspection_sheet_dimensions(tmp_path: Path) -> None:
    views = {}
    for i, (vid, _lbl) in enumerate(INSPECTION_SHEET_VIEWS):
        vp = tmp_path / f"{vid}.png"
        Image.fromarray(np.full((128, 128, 3), (30 + i * 20, 90, 140), dtype=np.uint8)).save(vp)
        views[vid] = vp

    out_png = tmp_path / "sheet.png"
    compose_3x3_inspection_sheet(
        views, out_png, asset_name="TestProp", subtitle="Unit Test", stats_lines=["Tris: 12,345", "QC OK"], tile_size=128
    )
    assert out_png.exists()
    with Image.open(out_png) as im:
        w, h = im.size
    assert w == 12 * 4 + 128 * 3
    assert h > 12 * 4 + 128 * 3 + 60


@pytest.mark.ui
def test_workflow_panel_inspection_sheet_and_clipboard(qapp, tmp_path: Path) -> None:
    from forge3d.ui.widgets.workflow_panel import InspectionSheetDialog, WorkflowPanel

    wp = WorkflowPanel(AppSettings())
    assert hasattr(wp, "btn_sheet")
    assert not wp.btn_sheet.isEnabled()

    glb = tmp_path / "demo.glb"
    glb.write_bytes(b"glTF")
    m = AssetWorkflowManifest(
        run_id="wf_t",
        project_root=str(tmp_path),
        config=AssetWorkflowConfig(asset_name="Demo"),
        final_exported_glb=str(glb),
        completed=True,
        reference_utilization={"supplied_views": ["front", "top"], "projected_user_views": ["front", "top"], "unused_views": []},
        texture_quality_report={"roughness_mean": 0.78, "metallic_high_pct": 12.0, "warnings": []},
    )
    wp.apply_manifest(m, 1.0)
    assert wp.btn_sheet.isEnabled()
    assert "2/2" in wp.qc_summary_lbl.text()
    assert "QC OK" in wp.qc_summary_lbl.text()

    sheet_p = tmp_path / "s.png"
    Image.fromarray(np.full((64, 64, 3), (80, 120, 160), dtype=np.uint8)).save(sheet_p)
    dlg = InspectionSheetDialog(sheet_p)
    assert dlg.copy_to_clipboard()
    cb_img = qapp.clipboard().image()
    assert not cb_img.isNull()
    dlg.close()
    wp.close()
