"""Milestone R2-A controlled Drake V2 / V3 / V4 texture generation & visual-checkpoint runner.

Strictly fixed Drake geometry:
  - UV proxy: H:\\Forge3D\\Projects\\Drake_C2_Master\\textures\\phase5a1_v01\\uv_4k\\drake_70k_uv.glb
  - Clean 4K bakes: textures\\phase5a2_1_v01\\bakes_clean_4k\\bake_clean_manifest.json
  - V0 baseline (read-only): exports\\phase5a2_1_v01\\Drake_C2_70k_PBR_4K_v5a2_1.glb
  - V1 baseline (read-only): exports\\r1_v01\\Drake_C2_70k_PBR_4K_r1_v01.glb

Modes (sequential, stage-cached, zero overwrites to prior milestones):
  --stage marigold_infer : Run Marigold-IID Lighting & Appearance across 8 Drake refs + build inspection strip
  --stage v2_build       : Fuse & project V2 4K textures + export Drake_C2_70k_PBR_4K_r2_V2.glb
  --stage mvadapter_cond : Render 6 MV-Adapter pos/normal/depth/sil conditioning views + inspection strip
  --stage mvadapter_infer: Run MV-Adapter IG2MV SDXL (6-view 768x768) + inspection strip
  --stage v3_build       : Project V3 6-view RGB onto 4K UV atlas + export Drake_C2_70k_PBR_4K_r2_V3.glb
  --stage v4_build       : Composite V4 hybrid (V2 + color-matched V3 + provenance) + export GLB
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

# Isolate Forge3D settings so %APPDATA%\Forge3D\settings.json is NEVER touched
_TMP_CFG = tempfile.mkdtemp(prefix="forge3d_r2_cfg_")
os.environ.setdefault("FORGE3D_CONFIG_DIR", _TMP_CFG)

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.texturing.ai_adapters import (
    MarigoldIidAppearanceAdapter,
    MarigoldIidLightingAdapter,
    MvAdapterSdxlAdapter,
)
from forge3d.texturing.ai_fusion import (
    V4_PROVENANCE_COLORS_RGB,
    calibrate_marigold_scalar_map,
    composite_hybrid_v4,
    fuse_intrinsic_albedo,
    project_mvadapter_views_to_uv,
    project_scalar_pbr_maps,
)
from forge3d.texturing.ai_worker_interface import (
    DelightRequest,
    MaterialEstimateRequest,
    MultiviewSynthRequest,
)
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
from forge3d.texturing.materials import auto_infer_material_zones, synthesize_pbr_maps
from forge3d.texturing.pipeline import Phase5A2Pipeline, _load_gray_float
from forge3d.texturing.projection import (
    extract_reference_foreground,
    project_multiview_references,
)
from forge3d.texturing.schemas import (
    MaterialZoneConfig,
    PlaneDomain,
    ProjectionConfig,
    ReferenceViewSpec,
    StylizedMaterialConfig,
)
from forge3d.texturing.unseen_fill import complete_unseen_surfaces, dilate_into_gutter
from forge3d.texturing.uv_raster import rasterize_uv_position_normal

DRAKE_PROJ = Path(r"H:\Forge3D\Projects\Drake_C2_Master")
MODELS_DIR = Path(r"H:\Forge3D\Models")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

UV_GLB = DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"
BAKE_MANIFEST = DRAKE_PROJ / r"textures\phase5a2_1_v01\bakes_clean_4k\bake_clean_manifest.json"
ASM_JSON = DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d.json"
PREV_CAMS_DIR = DRAKE_PROJ / r"textures\phase5a2_1_v01\drake_70k_4k\_proj_cams"
PREV_F32_DIR = DRAKE_PROJ / r"textures\phase5a2_1_v01\drake_70k_4k\_f32_cache"

R2_TEX_ROOT = DRAKE_PROJ / r"textures\r2_v01"
R2_EXP_ROOT = DRAKE_PROJ / r"exports\r2_v01"
AI_CACHE = R2_TEX_ROOT / "_ai_cache"

MV_VIEWS = ["front", "left", "back", "right", "mvadapter_top", "mvadapter_bottom"]


def _load_font(sz: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for c in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _save_strip(items: list[tuple[str, str | Path]], out_path: Path, *, cols: int = 4, tile: int = 420, title: str = "") -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = (len(items) + cols - 1) // cols
    hdr_h = 40 if title else 6
    lbl_h = 26
    pad = 8
    canvas = Image.new("RGB", (cols * (tile + pad) + pad, hdr_h + rows * (tile + lbl_h + pad) + pad), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 8), title, fill=(238, 243, 250), font=_load_font(20))
    f_lbl = _load_font(13)
    for i, (lbl, p) in enumerate(items):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile + pad)
        y0 = hdr_h + r * (tile + lbl_h + pad)
        draw.rectangle([x0, y0, x0 + tile, y0 + tile + lbl_h], fill=(32, 36, 44))
        if p and Path(p).exists():
            with Image.open(p) as im:
                if im.mode in ("RGBA", "LA"):
                    bg = Image.new("RGBA", im.size, (118, 122, 128, 255))
                    bg.alpha_composite(im.convert("RGBA"))
                    rgb = bg.convert("RGB")
                elif im.mode == "L":
                    rgb = im.convert("RGB")
                else:
                    rgb = im.convert("RGB")
                rgb.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(rgb, (x0 + (tile - rgb.width) // 2, y0 + (tile - rgb.height) // 2))
        draw.text((x0 + 6, y0 + tile + 5), lbl, fill=(225, 232, 242), font=f_lbl)
    canvas.save(str(out_path))
    return out_path


def _find_ref(sub: str, pattern: str) -> str:
    matches = sorted((DRAKE_PROJ / sub).glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Missing ref: {DRAKE_PROJ / sub / pattern}")
    return str(matches[0])


def _get_drake_views() -> tuple[list[ReferenceViewSpec], PlaneDomain]:
    d_asm = json.loads(ASM_JSON.read_text(encoding="utf-8"))
    cs = d_asm["nodes"]["comp_d7339e554c7d"]["cut_spec"]
    head_plane = PlaneDomain(
        origin=[float(v) for v in cs["plane_origin"]],
        normal=[float(v) for v in cs["plane_normal"]],
        keep_side="positive",
        collar_width=0.06,
        exclude_aabbs=list(cs.get("protected_aabbs") or []),
        keep_primary_island_only=True,
    )
    views = [
        ReferenceViewSpec(view_name="front", image_path=_find_ref("references/originals", "*_Drake_Front.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="back", image_path=_find_ref("references/originals", "*_Drake_Back.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="left", image_path=_find_ref("references/originals", "*_Drake_Left.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="right", image_path=_find_ref("references/originals", "*_Drake_Right.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="front", image_path=_find_ref("components/comp_d7339e554c7d/refs/dedicated", "Drake_Front.png"), priority="dedicated", domain_id="head", component_domain=head_plane, weight_multiplier=1.6),
        ReferenceViewSpec(view_name="back", image_path=_find_ref("components/comp_d7339e554c7d/refs/dedicated", "Drake_Back.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="left", image_path=_find_ref("components/comp_d7339e554c7d/refs/dedicated", "Drake_Left.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="right", image_path=_find_ref("components/comp_d7339e554c7d/refs/dedicated", "Drake_Right.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
    ]
    return views, head_plane


def _get_drake_style_cfg() -> StylizedMaterialConfig:
    return StylizedMaterialConfig(
        style_mode="stylized",
        ao_policy="reference_projected",
        ao_observed_strength=0.22,
        ao_unseen_strength=0.62,
        ao_floor=0.60,
        normal_strength=0.82,
        shadow_lift_floor_l=18.0,
        max_metallic_cap=0.88,
        min_dielectric_roughness=0.46,
        enable_auto_zone_inference=True,
        asset_hint="organic_creature",
    )


def _get_drake_proj_cfg(views: list[ReferenceViewSpec]) -> ProjectionConfig:
    return ProjectionConfig(
        views=views,
        render_resolution=1024,
        silhouette_erode_px=3,
        max_silhouette_snap_px=6,
        depth_tolerance_ratio=0.012,
        min_ndotv=0.14,
        angle_power=3.4,
        enable_color_balancing=True,
        delight_specular_strength=0.20,  # lighter pre-delight when Marigold handles delighting!
        delight_ao_strength=0.12,
        delight_directional_strength=0.08,
        projection_mode="dominant_view",
        dominant_sharpness=12.0,
        dominant_secondary_ratio=0.72,
        max_secondary_de=16.0,
        use_edge_aware_registration=True,
        use_analytical_uv_raster=True,
        primary_view_name="front",
        primary_view_preservation=True,
        primary_ownership_min_ndotv=0.26,
        primary_transition_width=0.14,
        primary_disagreement_reject_de=16.0,
        seam_gradient_avoidance=0.30,
        enable_dis_flow_registration=False,
    )


def _load_drake_bakes(res: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    bm = json.loads(BAKE_MANIFEST.read_text(encoding="utf-8"))
    comp_bake = bm["components"][0]
    maps = comp_bake["maps"]
    with Image.open(maps["uv_island_mask"]) as iim:
        island_mask = np.asarray(iim.convert("RGB"))[:, :, 0] > 127
    pos_ws, nrm_ws, anal_mask = rasterize_uv_position_normal(
        UV_GLB, res, object_name=comp_bake["component_name"], use_smooth_normals=True
    )
    island_mask = anal_mask | island_mask
    ao_map = _load_gray_float(maps.get("ao"), (res, res))
    if ao_map is None:
        ao_map = np.ones((res, res), dtype=np.float32)
    curv_map = _load_gray_float(maps.get("curvature"), (res, res))
    cav_map = _load_gray_float(maps.get("cavity"), (res, res))
    return pos_ws, nrm_ws, island_mask, ao_map, curv_map, cav_map, maps


def _save_png(arr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(str(path))
    return str(path)


def _run_marigold_infer(steps: int = 4, seed: int = 42, force: bool = False) -> dict[str, Any]:
    views, _ = _get_drake_views()
    gpu = GpuResourceManager(reserve_mb=2048.0, budget_mb=14500.0)
    light_dir = AI_CACHE / "marigold_lighting"
    app_dir = AI_CACHE / "marigold_appearance"
    light_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {"lighting": {}, "appearance": {}, "steps": steps, "seed": seed}

    # 1. Marigold-IID Lighting (sequential GPU residency)
    l_adapter = MarigoldIidLightingAdapter(MODELS_DIR / "prs-eth" / "marigold-iid-lighting-v1-1", gpu)
    t_l_load = 0.0
    t_l_infer = 0.0
    peak_l_vram = 0.0
    need_light = [v for v in views if force or not (light_dir / f"{v.domain_id}_{v.view_name}_albedo.png").exists()]
    if need_light:
        l_load_res = l_adapter.load()
        t_l_load = float(l_load_res.get("load_seconds", 0.0))
        print(f"[Marigold-Lighting] loaded in {t_l_load:.2f}s (alloc={l_load_res.get('vram_allocated_mb', 0):.0f} MiB)", flush=True)
        try:
            for v in need_light:
                key = f"{v.domain_id}_{v.view_name}"
                resp = l_adapter.delight(
                    DelightRequest(
                        input_image_path=v.image_path,
                        output_albedo_path=str(light_dir / f"{key}_albedo.png"),
                        output_shading_path=str(light_dir / f"{key}_shading.png"),
                        output_residual_path=str(light_dir / f"{key}_residual.png"),
                        denoising_steps=steps,
                        seed=seed,
                    )
                )
                if not resp.ok:
                    raise RuntimeError(f"Marigold Lighting failed on {key}: {resp.error}")
                t_l_infer += resp.elapsed_seconds
                peak_l_vram = max(peak_l_vram, resp.peak_vram_mb)
                print(f"  [Lighting] {key}: {resp.elapsed_seconds:.2f}s peak_vram={resp.peak_vram_mb:.0f} MiB", flush=True)
        finally:
            l_adapter.unload()
    meta["lighting"] = {
        "model_id": "marigold-iid-lighting-v1-1",
        "load_seconds": round(t_l_load, 3),
        "inference_seconds": round(t_l_infer, 3),
        "peak_vram_mb": round(peak_l_vram, 1),
        "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
        "views_processed": len(need_light),
    }

    # 2. Marigold-IID Appearance (after Lighting fully unloaded!)
    a_adapter = MarigoldIidAppearanceAdapter(MODELS_DIR / "prs-eth" / "marigold-iid-appearance-v1-1", gpu)
    t_a_load = 0.0
    t_a_infer = 0.0
    peak_a_vram = 0.0
    need_app = [v for v in views if force or not (app_dir / f"{v.domain_id}_{v.view_name}_roughness.png").exists()]
    if need_app:
        a_load_res = a_adapter.load()
        t_a_load = float(a_load_res.get("load_seconds", 0.0))
        print(f"[Marigold-Appearance] loaded in {t_a_load:.2f}s (alloc={a_load_res.get('vram_allocated_mb', 0):.0f} MiB)", flush=True)
        try:
            for v in need_app:
                key = f"{v.domain_id}_{v.view_name}"
                resp = a_adapter.estimate_materials(
                    MaterialEstimateRequest(
                        input_image_path=v.image_path,
                        output_albedo_path=str(app_dir / f"{key}_albedo.png"),
                        output_roughness_path=str(app_dir / f"{key}_roughness.png"),
                        output_metallic_path=str(app_dir / f"{key}_metallic.png"),
                        denoising_steps=steps,
                        seed=seed,
                    )
                )
                if not resp.ok:
                    raise RuntimeError(f"Marigold Appearance failed on {key}: {resp.error}")
                t_a_infer += resp.elapsed_seconds
                peak_a_vram = max(peak_a_vram, resp.peak_vram_mb)
                print(f"  [Appearance] {key}: {resp.elapsed_seconds:.2f}s peak_vram={resp.peak_vram_mb:.0f} MiB", flush=True)
        finally:
            a_adapter.unload()
    meta["appearance"] = {
        "model_id": "marigold-iid-appearance-v1-1",
        "load_seconds": round(t_a_load, 3),
        "inference_seconds": round(t_a_infer, 3),
        "peak_vram_mb": round(peak_a_vram, 1),
        "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
        "views_processed": len(need_app),
    }

    # Build Visual Checkpoint 1 inspection strip (Front Global + Front Head)
    strip = _save_strip(
        [
            ("Global Front Input", views[0].image_path),
            ("Lighting: Albedo", light_dir / "global_front_albedo.png"),
            ("Lighting: Shading", light_dir / "global_front_shading.png"),
            ("Lighting: Residual", light_dir / "global_front_residual.png"),
            ("Head Front Input", views[4].image_path),
            ("Appearance: Albedo", app_dir / "head_front_albedo.png"),
            ("Appearance: Roughness", app_dir / "head_front_roughness.png"),
            ("Appearance: Metallic", app_dir / "head_front_metallic.png"),
            ("Global Front Roughness", app_dir / "global_front_roughness.png"),
            ("Global Front Metallic", app_dir / "global_front_metallic.png"),
            ("Head Lighting Albedo", light_dir / "head_front_albedo.png"),
            ("Global Back Lighting Alb", light_dir / "global_back_albedo.png"),
        ],
        AI_CACHE / "checkpoint1_marigold_raw.png",
        cols=4,
        tile=380,
        title="R2-A Checkpoint 1 — Raw Marigold-IID Lighting & Appearance Outputs (Drake)",
    )
    meta["checkpoint_strip"] = str(strip)
    (AI_CACHE / "marigold_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Checkpoint 1 strip: {strip}", flush=True)
    return meta


def _build_v2(
    *,
    chroma_preserve: float = 0.80,
    detail_preserve: float = 0.65,
    ai_rough_blend: float = 0.45,
    ai_metal_blend: float = 0.45,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    views, head_plane = _get_drake_views()
    light_dir = AI_CACHE / "marigold_lighting"
    app_dir = AI_CACHE / "marigold_appearance"
    fused_dir = AI_CACHE / "v2_fused_refs"
    fused_dir.mkdir(parents=True, exist_ok=True)
    out_dir = R2_TEX_ROOT / "V2_marigold"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fuse Marigold Lighting albedo with original refs (preserves RGBA alpha, chroma & scale details!)
    fused_views: list[ReferenceViewSpec] = []
    for v in views:
        key = f"{v.domain_id}_{v.view_name}"
        orig_rgb, fg_mask, _ = extract_reference_foreground(v.image_path, erode_px=0)
        with Image.open(v.image_path) as oim:
            orig_alpha = np.asarray(oim.convert("RGBA"))[:, :, 3]
        with Image.open(light_dir / f"{key}_albedo.png") as mim:
            mg_rgb = np.asarray(mim.convert("RGB"))
        fused_rgb = fuse_intrinsic_albedo(
            orig_rgb,
            mg_rgb,
            fg_mask,
            chroma_preserve=chroma_preserve,
            detail_preserve=detail_preserve,
            luma_anchor_strength=0.45,
        )
        rgba_out = np.dstack([fused_rgb, orig_alpha])
        fp = fused_dir / f"{key}_fused.png"
        Image.fromarray(rgba_out, mode="RGBA").save(str(fp))
        fv = v.model_copy(deep=True)
        fv.image_path = str(fp)
        fused_views.append(fv)

    # Load cached projection cameras & exact analytical UV pos/normal
    cams_by_dom = {
        "global": json.loads((PREV_CAMS_DIR / "global" / "cameras.json").read_text(encoding="utf-8")),
        "head": json.loads((PREV_CAMS_DIR / "head" / "cameras.json").read_text(encoding="utf-8")),
    }
    gbmin, gbmax = cams_by_dom["global"]["bbox_min"], cams_by_dom["global"]["bbox_max"]
    bbox_diag = float(np.linalg.norm(np.asarray(gbmax) - np.asarray(gbmin)))

    res = 4096
    pad_px = 16
    pos_ws, nrm_ws, island_mask, ao_map, curv_map, cav_map, bake_maps = _load_drake_bakes(res)
    style_cfg = _get_drake_style_cfg()
    pcfg = _get_drake_proj_cfg(fused_views)

    proj = project_multiview_references(pos_ws, nrm_ws, island_mask, pcfg, cams_by_dom, bbox_diag=bbox_diag)
    albedo_obs = proj["albedo_f32"]
    obs_mask = proj["observed_mask"]
    prov = proj["provenance"]
    conf = proj["confidence"]
    dis_mask = proj["disagree_mask"]
    reg_info = proj["registration"]

    # Complete unseen surfaces cleanly (zero asset hardcoding)
    zcfg_base = MaterialZoneConfig(asset_name="Drake_C2_V2", default_preset_id="reptilian_scales", style_config=style_cfg, min_region_px=64)
    albedo_full, prov_full, _ = complete_unseen_surfaces(
        albedo_obs, obs_mask, prov, island_mask, pos_ws, nrm_ws,
        bbox_diag=bbox_diag, zone_config=zcfg_base, ao_map=ao_map,
        enable_symmetry_fill=True, symmetry_max_lab_de=18.0, inpaint_radius_px=6,
    )

    # Unsupervised auto-zones for base stylized PBR bounds
    zone_idx, eff_zcfg = auto_infer_material_zones(
        albedo_full, island_mask, curvature_map=curv_map, provenance=prov_full,
        style_config=style_cfg, min_region_px=64,
    )
    pbr = synthesize_pbr_maps(
        albedo_full, island_mask, zone_idx, eff_zcfg,
        ao_map=ao_map, curvature_map=curv_map, cavity_map=cav_map, provenance=prov_full,
    )

    # Project calibrated Marigold-IID Appearance roughness & metallic onto exact same UV space!
    cal_dir = AI_CACHE / "marigold_appearance_cal"
    cal_dir.mkdir(parents=True, exist_ok=True)
    scalar_entries = []
    for v in views:
        key = f"{v.domain_id}_{v.view_name}"
        _, fg_v, _ = extract_reference_foreground(v.image_path, erode_px=0)
        with Image.open(app_dir / f"{key}_roughness.png") as rim:
            r_raw = np.asarray(rim.convert("L"), dtype=np.float32) / 255.0
        with Image.open(app_dir / f"{key}_metallic.png") as mim:
            m_raw = np.asarray(mim.convert("L"), dtype=np.float32) / 255.0
        r_cal = calibrate_marigold_scalar_map(r_raw, fg_v, kind="roughness")
        m_cal = calibrate_marigold_scalar_map(m_raw, fg_v, kind="metallic")
        rc_p = cal_dir / f"{key}_roughness_cal.png"
        mc_p = cal_dir / f"{key}_metallic_cal.png"
        Image.fromarray(np.clip(np.round(r_cal * 255.0), 0, 255).astype(np.uint8), mode="L").save(str(rc_p))
        Image.fromarray(np.clip(np.round(m_cal * 255.0), 0, 255).astype(np.uint8), mode="L").save(str(mc_p))
        scalar_entries.append(
            {
                "domain_id": v.domain_id,
                "view_name": v.view_name,
                "roughness_path": str(rc_p),
                "metallic_path": str(mc_p),
                "ref_mask_path": v.image_path,
                "reg": reg_info.get(f"{v.domain_id}:{v.view_name}"),
                "weight_multiplier": v.weight_multiplier,
                "domain_spec": head_plane.model_dump(mode="json") if v.domain_id == "head" else None,
            }
        )
    mg_pbr = project_scalar_pbr_maps(
        pos_ws, nrm_ws, island_mask, scalar_entries, cams_by_dom, bbox_diag=bbox_diag
    )
    mg_obs = mg_pbr["observed_mask"]
    r_r1 = pbr["roughness_u8"].astype(np.float32) / 255.0
    m_r1 = pbr["metallic_u8"].astype(np.float32) / 255.0
    ao_u8 = pbr["ao_u8"]

    # Confidence-gated blending keeping stylized physical bounds (no glossy skin/scales, no black chrome!)
    r_ai = np.clip(mg_pbr["roughness_f32"], 0.20, 0.96)
    m_ai = np.clip(mg_pbr["metallic_f32"], 0.0, style_cfg.max_metallic_cap)

    w_r = np.where(mg_obs, float(ai_rough_blend) * np.clip(conf, 0.2, 1.0), 0.0)
    w_m = np.where(mg_obs, float(ai_metal_blend) * np.clip(conf, 0.2, 1.0), 0.0)
    r_final = np.clip((1.0 - w_r) * r_r1 + w_r * r_ai, 0.16, 0.98)
    m_final = np.clip((1.0 - w_m) * m_r1 + w_m * m_ai, 0.0, style_cfg.max_metallic_cap)

    r_u8 = np.clip(np.round(r_final * 255.0), 0, 255).astype(np.uint8)
    m_u8 = np.clip(np.round(m_final * 255.0), 0, 255).astype(np.uint8)
    orm_u8 = np.stack([ao_u8, r_u8, m_u8], axis=2)

    base_dil = dilate_into_gutter(pbr["base_color_rgb"], island_mask, pad_px)
    r_dil = dilate_into_gutter(r_u8, island_mask, pad_px)
    m_dil = dilate_into_gutter(m_u8, island_mask, pad_px)
    orm_dil = dilate_into_gutter(orm_u8, island_mask, pad_px)

    # Save exact float32 arrays for V4 hybrid reuse
    np.save(str(out_dir / "_v2_albedo_f32.npy"), (pbr["base_color_rgb"].astype(np.float32) / 255.0))
    np.save(str(out_dir / "_v2_conf_f32.npy"), conf.astype(np.float32))
    np.save(str(out_dir / "_v2_prov_u8.npy"), prov_full.astype(np.uint8))
    np.save(str(out_dir / "_v2_disagree_bool.npy"), dis_mask.astype(bool))

    maps_out = {
        "base_color": _save_png(base_dil, out_dir / "base_color.png"),
        "normal_tangent": str(bake_maps["normal_tangent"]),
        "ao": _save_png(ao_u8, out_dir / "ao.png"),
        "roughness": _save_png(r_dil, out_dir / "roughness.png"),
        "metallic": _save_png(m_dil, out_dir / "metallic.png"),
        "orm": _save_png(orm_dil, out_dir / "orm.png"),
        "provenance": _save_png(dilate_into_gutter(pbr["provenance_rgb"], island_mask, 8), out_dir / "provenance.png"),
    }

    # Export V2 GLB
    R2_EXP_ROOT.mkdir(parents=True, exist_ok=True)
    exp_glb = R2_EXP_ROOT / "Drake_C2_70k_PBR_4K_r2_V2.glb"
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        pipe = Phase5A2Pipeline(bridge, godot_exe=GODOT_EXE)
        pipe.export_pbr_glb(
            UV_GLB, exp_glb,
            {"*": {
                "base_color": maps_out["base_color"],
                "normal_tangent": maps_out["normal_tangent"],
                "orm": maps_out["orm"],
                "normal_strength": style_cfg.normal_strength,
                "specular_ior_level": 0.44,
                "material_name": "Mat_Drake_R2_V2_PBR",
            }},
            expected_components=["Assembled_head"], run_godot_verify=False,
        )
    finally:
        bridge.disconnect(graceful=True)

    gv = run_godot_headless_import_smoke(exp_glb, GODOT_EXE, expected_components=["Assembled_head"])
    n_isl = max(1, int(np.sum(island_mask)))
    meta = {
        "variant": "V2",
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "output_resolution": 4096,
        "effective_source_resolution": "724x724 global + 627x627 head (Marigold proc_res=768)",
        "maps": maps_out,
        "direct_ref_coverage_pct": round(100.0 * float(np.sum(island_mask & (prov_full >= 1) & (prov_full <= 3))) / n_isl, 2),
        "unresolved_pct": round(100.0 * float(np.sum(island_mask & (prov_full == 0))) / n_isl, 2),
        "params": {
            "chroma_preserve": chroma_preserve,
            "detail_preserve": detail_preserve,
            "ai_rough_blend": ai_rough_blend,
            "ai_metal_blend": ai_metal_blend,
        },
        "godot_import": gv.model_dump(mode="json"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "v2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"V2 DONE: {exp_glb} ({meta['exported_glb_bytes'] / (1024**2):.1f} MiB), cov={meta['direct_ref_coverage_pct']}%, godot_ok={gv.godot_engine_import_ok}, {meta['elapsed_seconds']}s", flush=True)
    return meta


def _render_mvadapter_cond(res: int = 768) -> dict[str, Any]:
    cond_dir = AI_CACHE / "mvadapter_cond"
    cond_dir.mkdir(parents=True, exist_ok=True)
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        out = bridge.execute_tool(
            "render_projection_views",
            {
                "glb_path": str(UV_GLB),
                "output_dir": str(cond_dir),
                "views": MV_VIEWS,
                "resolution": int(res),
                "padding_factor": 1.10,
                "include_pos_normal_maps": True,
            },
            timeout=300.0,
        )
    finally:
        bridge.disconnect(graceful=True)

    items = [(f"POS: {v}", cond_dir / f"pos_{v}.png") for v in MV_VIEWS] + [
        (f"NRM: {v}", cond_dir / f"normal_{v}.png") for v in MV_VIEWS
    ]
    strip = _save_strip(
        items, AI_CACHE / "checkpoint2_mvadapter_cond.png",
        cols=6, tile=260,
        title="R2-A Checkpoint 2 — Blender MV-Adapter 6-View Position & Normal Conditioning (Zero nvdiffrast)",
    )
    out["checkpoint_strip"] = str(strip)
    print(f"Saved Checkpoint 2 conditioning strip: {strip}", flush=True)
    return out


def _run_mvadapter_infer(
    *,
    steps: int = 30,
    guidance: float = 3.0,
    ref_scale: float = 1.0,
    seed: int = 42,
    prompt: str = "",
    neg_prompt: str = "",
    cpu_offload: bool = True,
    out_subdir: str = "mvadapter_run1",
) -> dict[str, Any]:
    cond_dir = AI_CACHE / "mvadapter_cond"
    cam_json = json.loads((cond_dir / "cameras.json").read_text(encoding="utf-8"))
    cams = cam_json["cameras"]
    out_dir = AI_CACHE / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_ref = _find_ref("references/originals", "*_Drake_Front.png")

    eff_prompt = prompt or (
        "stylized fantasy game character 3d texture, blue-scaled bipedal drake creature, "
        "cream underbelly, ivory horns and claws, orange eyes, copper shoulder pauldron on anatomical left shoulder only, "
        "brown leather harness straps with brass buckles, clean even diffuse studio lighting, crisp scales"
    )
    eff_neg = neg_prompt or (
        "watermark, text, ugly, deformed, noisy, blurry, low contrast, harsh shadows, "
        "symmetric armor, duplicate shoulder pad, extra horns, extra eyes, photorealistic flash"
    )

    gpu = GpuResourceManager(reserve_mb=2048.0, budget_mb=14500.0)
    adapter = MvAdapterSdxlAdapter(
        adapter_dir=MODELS_DIR / "huanngzh" / "mv-adapter",
        sdxl_base_dir=MODELS_DIR / "stabilityai" / "stable-diffusion-xl-base-1.0",
        vae_dir=MODELS_DIR / "madebyollin" / "sdxl-vae-fp16-fix",
        gpu_manager=gpu,
        cpu_offload=cpu_offload,
    )
    t_load_res = adapter.load()
    print(f"[MV-Adapter] loaded in {t_load_res.get('load_seconds', 0):.2f}s (cpu_offload={t_load_res.get('cpu_offload')}, alloc={t_load_res.get('vram_allocated_mb', 0):.0f} MiB)", flush=True)
    try:
        resp = adapter.synthesize_multiview(
            MultiviewSynthRequest(
                master_reference_path=primary_ref,
                output_dir=str(out_dir),
                position_condition_paths={v: cams[v]["pos_png_path"] for v in MV_VIEWS},
                normal_condition_paths={v: cams[v]["normal_png_path"] for v in MV_VIEWS},
                prompt=eff_prompt,
                negative_prompt=eff_neg,
                views=MV_VIEWS,
                resolution=768,
                guidance_scale=guidance,
                num_inference_steps=steps,
                seed=seed,
            ),
            reference_conditioning_scale=ref_scale,
        )
    finally:
        adapter.unload()

    if not resp.ok:
        raise RuntimeError(f"MV-Adapter inference failed: {resp.error}")

    strip_items = [("Primary Ref", out_dir / "_preprocessed_ref.png")] + [
        (f"MV: {v}", resp.view_image_paths.get(v, "")) for v in MV_VIEWS
    ]
    strip = _save_strip(
        strip_items,
        AI_CACHE / f"checkpoint3_{out_subdir}.png",
        cols=4,
        tile=380,
        title=f"R2-A Checkpoint 3 — MV-Adapter IG2MV SDXL 6-View Output ({out_subdir}, seed={seed}, steps={steps}, cfg={guidance})",
    )
    meta = {
        "model_id": "mv-adapter-ig2mv-sdxl",
        "run_id": out_subdir,
        "load_seconds": float(t_load_res.get("load_seconds", 0.0)),
        "inference_seconds": resp.elapsed_seconds,
        "peak_vram_mb": resp.peak_vram_mb,
        "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
        "cpu_offload": bool(t_load_res.get("cpu_offload", cpu_offload)),
        "effective_resolution": 768,
        "steps": steps,
        "guidance_scale": guidance,
        "reference_conditioning_scale": ref_scale,
        "seed": seed,
        "prompt": eff_prompt,
        "negative_prompt": eff_neg,
        "view_image_paths": resp.view_image_paths,
        "checkpoint_strip": str(strip),
    }
    (out_dir / "mvadapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"MV-Adapter DONE: infer={resp.elapsed_seconds:.2f}s peak_vram={resp.peak_vram_mb:.0f} MiB strip={strip}", flush=True)
    return meta


def _build_v3(mv_run_subdir: str = "mvadapter_run1") -> dict[str, Any]:
    t0 = time.perf_counter()
    mv_dir = AI_CACHE / mv_run_subdir
    mv_meta = json.loads((mv_dir / "mvadapter_meta.json").read_text(encoding="utf-8"))
    cond_dir = AI_CACHE / "mvadapter_cond"
    mv_cams = json.loads((cond_dir / "cameras.json").read_text(encoding="utf-8"))
    gbmin, gbmax = mv_cams["bbox_min"], mv_cams["bbox_max"]
    bbox_diag = float(np.linalg.norm(np.asarray(gbmax) - np.asarray(gbmin)))

    out_dir = R2_TEX_ROOT / "V3_mvadapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = 4096
    pad_px = 16
    pos_ws, nrm_ws, island_mask, ao_map, curv_map, cav_map, bake_maps = _load_drake_bakes(res)
    style_cfg = _get_drake_style_cfg()

    proj_v3 = project_mvadapter_views_to_uv(
        pos_ws, nrm_ws, island_mask, mv_meta["view_image_paths"], mv_cams, bbox_diag=bbox_diag
    )
    alb_obs = proj_v3["albedo_f32"]
    obs_mask = proj_v3["observed_mask"]
    prov = np.where(obs_mask, 2, 0).astype(np.uint8)

    zcfg_base = MaterialZoneConfig(asset_name="Drake_C2_V3", default_preset_id="reptilian_scales", style_config=style_cfg, min_region_px=64)
    alb_full, prov_full, _ = complete_unseen_surfaces(
        alb_obs, obs_mask, prov, island_mask, pos_ws, nrm_ws,
        bbox_diag=bbox_diag, zone_config=zcfg_base, ao_map=ao_map,
        enable_symmetry_fill=False,  # preserve strict asymmetric shoulder armor!
        inpaint_radius_px=8,
    )
    zone_idx, eff_zcfg = auto_infer_material_zones(
        alb_full, island_mask, curvature_map=curv_map, provenance=prov_full,
        style_config=style_cfg, min_region_px=64,
    )
    pbr = synthesize_pbr_maps(
        alb_full, island_mask, zone_idx, eff_zcfg,
        ao_map=ao_map, curvature_map=curv_map, cavity_map=cav_map, provenance=prov_full,
    )

    np.save(str(out_dir / "_v3_albedo_f32.npy"), (pbr["base_color_rgb"].astype(np.float32) / 255.0))
    np.save(str(out_dir / "_v3_obs_bool.npy"), obs_mask.astype(bool))
    np.save(str(out_dir / "_v3_conf_f32.npy"), proj_v3["confidence"].astype(np.float32))

    maps_out = {
        "base_color": _save_png(dilate_into_gutter(pbr["base_color_rgb"], island_mask, pad_px), out_dir / "base_color.png"),
        "normal_tangent": str(bake_maps["normal_tangent"]),
        "ao": _save_png(pbr["ao_u8"], out_dir / "ao.png"),
        "roughness": _save_png(dilate_into_gutter(pbr["roughness_u8"], island_mask, pad_px), out_dir / "roughness.png"),
        "metallic": _save_png(dilate_into_gutter(pbr["metallic_u8"], island_mask, pad_px), out_dir / "metallic.png"),
        "orm": _save_png(dilate_into_gutter(pbr["orm_rgb"], island_mask, pad_px), out_dir / "orm.png"),
        "provenance": _save_png(dilate_into_gutter(pbr["provenance_rgb"], island_mask, 8), out_dir / "provenance.png"),
    }

    R2_EXP_ROOT.mkdir(parents=True, exist_ok=True)
    exp_glb = R2_EXP_ROOT / "Drake_C2_70k_PBR_4K_r2_V3.glb"
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        pipe = Phase5A2Pipeline(bridge, godot_exe=GODOT_EXE)
        pipe.export_pbr_glb(
            UV_GLB, exp_glb,
            {"*": {
                "base_color": maps_out["base_color"],
                "normal_tangent": maps_out["normal_tangent"],
                "orm": maps_out["orm"],
                "normal_strength": style_cfg.normal_strength,
                "specular_ior_level": 0.44,
                "material_name": "Mat_Drake_R2_V3_PBR",
            }},
            expected_components=["Assembled_head"], run_godot_verify=False,
        )
    finally:
        bridge.disconnect(graceful=True)

    gv = run_godot_headless_import_smoke(exp_glb, GODOT_EXE, expected_components=["Assembled_head"])
    n_isl = max(1, int(np.sum(island_mask)))
    meta = {
        "variant": "V3",
        "mv_run_id": mv_run_subdir,
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "output_resolution": 4096,
        "effective_source_resolution": "768x768 × 6 views (MV-Adapter IG2MV SDXL; NOT native 4K)",
        "maps": maps_out,
        "ai_generated_coverage_pct": proj_v3["observed_pct"],
        "unresolved_pct": round(100.0 * float(np.sum(island_mask & (prov_full == 0))) / n_isl, 2),
        "seed": mv_meta.get("seed"),
        "godot_import": gv.model_dump(mode="json"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "v3_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"V3 DONE: {exp_glb} ({meta['exported_glb_bytes'] / (1024**2):.1f} MiB), ai_cov={meta['ai_generated_coverage_pct']}%, godot_ok={gv.godot_engine_import_ok}, {meta['elapsed_seconds']}s", flush=True)
    return meta


def _build_v4() -> dict[str, Any]:
    t0 = time.perf_counter()
    v2_dir = R2_TEX_ROOT / "V2_marigold"
    v3_dir = R2_TEX_ROOT / "V3_mvadapter"
    out_dir = R2_TEX_ROOT / "V4_hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = 4096
    pad_px = 16
    _, _, island_mask, ao_map, curv_map, cav_map, bake_maps = _load_drake_bakes(res)
    style_cfg = _get_drake_style_cfg()

    v2_alb = np.load(str(v2_dir / "_v2_albedo_f32.npy"))
    v2_conf = np.load(str(v2_dir / "_v2_conf_f32.npy"))
    v2_prov = np.load(str(v2_dir / "_v2_prov_u8.npy"))
    v2_dis = np.load(str(v2_dir / "_v2_disagree_bool.npy"))
    v3_alb = np.load(str(v3_dir / "_v3_albedo_f32.npy"))
    v3_obs = np.load(str(v3_dir / "_v3_obs_bool.npy"))

    comp = composite_hybrid_v4(
        v2_alb, v2_conf, v2_prov, v2_dis, v3_alb, v3_obs, island_mask,
        high_conf_thresh=0.40, low_conf_thresh=0.14, feather_sigma=2.0,
    )
    alb_v4 = comp["albedo_f32"]
    prov_v4 = comp["provenance_v4"]
    trust_v2 = comp["trust_v2"]

    # Reuse V2's Marigold-fused ORM where V2 is trusted, R1 auto-zone ORM where V3 fills
    with Image.open(v2_dir / "orm.png") as o2:
        orm_v2 = np.asarray(o2.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(v3_dir / "orm.png") as o3:
        orm_v3 = np.asarray(o3.convert("RGB"), dtype=np.float32) / 255.0
    orm_blend = np.clip(trust_v2[:, :, None] * orm_v2 + (1.0 - trust_v2[:, :, None]) * orm_v3, 0.0, 1.0)
    orm_u8 = np.clip(np.round(orm_blend * 255.0), 0, 255).astype(np.uint8)
    base_u8 = np.clip(np.round(alb_v4 * 255.0), 0, 255).astype(np.uint8)

    maps_out = {
        "base_color": _save_png(dilate_into_gutter(base_u8, island_mask, pad_px), out_dir / "base_color.png"),
        "normal_tangent": str(bake_maps["normal_tangent"]),
        "ao": _save_png(orm_u8[:, :, 0], out_dir / "ao.png"),
        "roughness": _save_png(dilate_into_gutter(orm_u8[:, :, 1], island_mask, pad_px), out_dir / "roughness.png"),
        "metallic": _save_png(dilate_into_gutter(orm_u8[:, :, 2], island_mask, pad_px), out_dir / "metallic.png"),
        "orm": _save_png(dilate_into_gutter(orm_u8, island_mask, pad_px), out_dir / "orm.png"),
        "provenance": _save_png(dilate_into_gutter(comp["provenance_viz_rgb"], island_mask, 8), out_dir / "provenance_v4.png"),
        "trust_v2": _save_png(dilate_into_gutter(np.clip(np.round(trust_v2 * 255.0), 0, 255).astype(np.uint8), island_mask, 8), out_dir / "trust_v2_mask.png"),
    }

    R2_EXP_ROOT.mkdir(parents=True, exist_ok=True)
    exp_glb = R2_EXP_ROOT / "Drake_C2_70k_PBR_4K_r2_V4.glb"
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        pipe = Phase5A2Pipeline(bridge, godot_exe=GODOT_EXE)
        pipe.export_pbr_glb(
            UV_GLB, exp_glb,
            {"*": {
                "base_color": maps_out["base_color"],
                "normal_tangent": maps_out["normal_tangent"],
                "orm": maps_out["orm"],
                "normal_strength": style_cfg.normal_strength,
                "specular_ior_level": 0.44,
                "material_name": "Mat_Drake_R2_V4_PBR",
            }},
            expected_components=["Assembled_head"], run_godot_verify=False,
        )
    finally:
        bridge.disconnect(graceful=True)

    gv = run_godot_headless_import_smoke(exp_glb, GODOT_EXE, expected_components=["Assembled_head"])
    meta = {
        "variant": "V4",
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "output_resolution": 4096,
        "effective_source_resolution": "Hybrid: 724²/627² Marigold-corrected refs + 768² MV-Adapter fill",
        "maps": maps_out,
        "provenance_shares_pct": comp["coverage_shares_pct"],
        "godot_import": gv.model_dump(mode="json"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "v4_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"V4 DONE: {exp_glb} ({meta['exported_glb_bytes'] / (1024**2):.1f} MiB), shares={comp['coverage_shares_pct']}, godot_ok={gv.godot_engine_import_ok}, {meta['elapsed_seconds']}s", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["marigold_infer", "v2_build", "mvadapter_cond", "mvadapter_infer", "v3_build", "v4_build"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--marigold-steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--ref-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mv-run-subdir", default="mvadapter_run1")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--neg-prompt", default="")
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "marigold_infer":
        _run_marigold_infer(steps=args.marigold_steps, seed=args.seed, force=args.force)
    elif args.stage == "v2_build":
        _build_v2()
    elif args.stage == "mvadapter_cond":
        _render_mvadapter_cond(res=768)
    elif args.stage == "mvadapter_infer":
        _run_mvadapter_infer(
            steps=args.steps, guidance=args.guidance, ref_scale=args.ref_scale,
            seed=args.seed, prompt=args.prompt, neg_prompt=args.neg_prompt,
            cpu_offload=(not args.no_offload), out_subdir=args.mv_run_subdir,
        )
    elif args.stage == "v3_build":
        _build_v3(mv_run_subdir=args.mv_run_subdir)
    elif args.stage == "v4_build":
        _build_v4()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
