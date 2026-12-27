"""Unified Forge3D visual & technical evaluation harness (R1+).

Reuses immutable masters, cached proxies/UVs/bakes, and produces:
  - Controlled A-F lighting & AO ablation (Scout)
  - Novel-view + source-view + macro close-up + gameplay-distance Blender & Godot 4.7.2 renders
  - 5 compact, clearly labeled high-resolution PNG comparison sheets (no giant HTML reports)
  - Machine-readable JSON metrics (SSIM, foreground brightness, 4-sphere swatch parity,
    coverage/provenance, Chest lock-swap SHA isolation, eye/hand diagnostics, timings, RAM/VRAM,
    immutable master integrity)
  - Versioned interactive Godot showcase (`H:\\Forge3D\\GodotShowcase_R1\\`)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import trimesh
from PIL import Image, ImageDraw, ImageFont

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import BlenderMode
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.assembly_align import align_rigid_attachment_to_socket, export_detached_or_hidden_variant
from forge3d.texturing.eye_geometry import (
    ProceduralEyeConfig,
    analyze_eye_sockets,
    analyze_hand_geometry,
    attach_procedural_eyes_to_glb,
    sample_iris_color_from_ref,
)
from forge3d.texturing.godot_smoke import render_godot_pbr_screenshots, run_godot_headless_import_smoke
from forge3d.texturing.pipeline import Phase5A2Pipeline
from forge3d.texturing.schemas import (
    MaterialZoneConfig,
    MaterialZoneSpec,
    PlaneDomain,
    ProjectionConfig,
    ReferenceViewSpec,
    StylizedMaterialConfig,
)
from forge3d.texturing.stage_cache import compute_r1_stage_cache_key, load_cached_stage_result, save_stage_cache_manifest

ALGO_VERSION = "r1_v2"

PROJECTS: dict[str, Path] = {
    "drake": Path(r"H:\Forge3D\Projects\Drake_C2_Master"),
    "scout": Path(r"H:\Forge3D\Projects\Scout_Human_Master"),
    "chest": Path(r"H:\Forge3D\Projects\Treasure_Chest_Modular_Master"),
}
GODOT_EXE_DEFAULT = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")
EVAL_ROOT_DEFAULT = Path(r"H:\Forge3D\Evaluation")
SHOWCASE_5A2_DIR = Path(r"H:\Forge3D\GodotShowcase_Phase5A2")
SHOWCASE_R1_DIR = Path(r"H:\Forge3D\GodotShowcase_R1")
SETTINGS_PATH = Path(os.environ.get("APPDATA", "")) / "Forge3D" / "settings.json"


@dataclass
class EvalConfig:
    assets: list[str] = field(default_factory=lambda: ["drake", "scout", "chest"])
    tag: str = "r1_v01"
    baseline: str = "phase5a2_1_v01"
    stages: set[str] = field(default_factory=lambda: {"ablation", "texture", "render", "godot", "sheets", "showcase"})
    engines: set[str] = field(default_factory=lambda: {"blender", "godot"})
    use_cache: bool = True
    enable_dis_flow: bool = False
    eval_root: Path = EVAL_ROOT_DEFAULT
    godot_exe: Path = GODOT_EXE_DEFAULT


def _load_font(sz: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _probe_vram_used_mb() -> float:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if p.returncode == 0 and p.stdout.strip():
            return float(p.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return 0.0


def _find_ref(proj: Path, sub: str, pattern: str) -> str:
    matches = sorted((proj / sub).glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Reference not found: {proj / sub / pattern}")
    return str(matches[0])


def _make_contact_sheet(
    items: list[tuple[str, str | Path]],
    out_path: Path,
    *,
    cols: int = 4,
    tile_sz: int = 480,
    title: str = "",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid = [(lbl, Path(p)) for lbl, p in items if p and Path(p).exists()]
    if not valid:
        raise ValueError(f"No valid images for sheet {out_path}")
    rows = (len(valid) + cols - 1) // cols
    hdr_h = 46 if title else 8
    lbl_h = 30
    pad = 8
    cw = cols * (tile_sz + pad) + pad
    ch = hdr_h + rows * (tile_sz + lbl_h + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (18, 21, 27))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(22)
    f_lbl = _load_font(14)
    if title:
        draw.text((pad + 4, 10), title, fill=(238, 243, 250), font=f_hdr)
    for idx, (lbl, p) in enumerate(valid):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_sz + pad)
        y0 = hdr_h + r * (tile_sz + lbl_h + pad)
        draw.rectangle([x0, y0, x0 + tile_sz, y0 + tile_sz + lbl_h], fill=(30, 34, 42))
        with Image.open(p) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (58, 62, 70, 255))
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            else:
                rgb = im.convert("RGB")
            rgb.thumbnail((tile_sz, tile_sz), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x0 + (tile_sz - rgb.width) // 2, y0 + (tile_sz - rgb.height) // 2))
        draw.text((x0 + 8, y0 + tile_sz + 6), lbl, fill=(228, 234, 244), font=f_lbl)
    canvas.save(str(out_path))
    return out_path


def _measure_foreground_brightness(png_path: str | Path) -> dict[str, Any]:
    """Measure asset brightness separating background (#3A3E46) from foreground pixels."""
    p = Path(png_path)
    if not p.exists():
        return {}
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    # Detect studio background from top-left corner median
    bg_rgb = np.median(arr[8:38, 8:38].reshape(-1, 3), axis=0)
    dist = np.linalg.norm(arr - bg_rgb[None, None, :], axis=2)
    fg = dist > 10.0
    if int(np.sum(fg)) < 100:
        return {"bg_luma": round(float(0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]), 1)}
    px = arr[fg]
    luma = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
    return {
        "bg_rgb": [round(float(x), 1) for x in bg_rgb],
        "bg_luma": round(float(0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]), 1),
        "fg_pct": round(100.0 * float(np.mean(fg)), 2),
        "fg_luma_mean": round(float(np.mean(luma)), 1),
        "fg_luma_p50": round(float(np.percentile(luma, 50)), 1),
        "fg_luma_p90": round(float(np.percentile(luma, 90)), 1),
        "fg_rgb_mean": [round(float(np.mean(px[:, c])), 1) for c in range(3)],
        "shadow_crush_lt15_pct": round(100.0 * float(np.mean(luma < 15.0)), 2),
        "highlight_clip_gt250_pct": round(100.0 * float(np.mean(luma > 250.0)), 2),
    }


def _measure_calibration_spheres(png_path: str | Path) -> dict[str, Any]:
    """Extract rough luminance across the 4 bottom-right calibration spheres (black/gray/white/chrome)."""
    p = Path(png_path)
    if not p.exists():
        return {}
    with Image.open(p) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    bg_rgb = np.median(arr[8:38, 8:38].reshape(-1, 3), axis=0)
    # Bottom-right band holding the 4 spheres
    roi = arr[int(h * 0.72) : int(h * 0.96), int(w * 0.56) : int(w * 0.99)]
    dist = np.linalg.norm(roi - bg_rgb[None, None, :], axis=2)
    # Split vertically-tight foreground connected components of sphere-like size
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats((dist > 6.0).astype(np.uint8), connectivity=8)
    spheres = []
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        bw, bh = int(stats[ci, cv2.CC_STAT_WIDTH]), int(stats[ci, cv2.CC_STAT_HEIGHT])
        if 80 <= area <= 14000 and 0.6 <= (bw / max(1, bh)) <= 1.6:
            cx, cy = float(centroids[ci, 0]), float(centroids[ci, 1])
            px = roi[labels == ci]
            lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
            spheres.append((cx, round(float(np.mean(lum)), 1), round(float(np.percentile(lum, 95)), 1)))
    spheres.sort(key=lambda t: t[0])
    # If >=4 blobs, pick the 4 rightmost (bottom-right row)
    if len(spheres) > 4:
        spheres = spheres[-4:]
    labels_out = ["black_4", "gray_18", "white_90", "chrome"]
    out = {}
    for i, sp in enumerate(spheres):
        lbl = labels_out[i] if i < len(labels_out) else f"sphere_{i}"
        out[lbl] = {"mean_luma": sp[1], "p95_luma": sp[2]}
    return out


def _compute_masked_ssim(ref_path: str | Path, render_path: str | Path) -> float | None:
    """Compute foreground-masked luminance SSIM between a front reference and aligned front render."""
    rp, np_ = Path(ref_path), Path(render_path)
    if not rp.exists() or not np_.exists():
        return None
    with Image.open(rp) as ir:
        ref = np.asarray(ir.convert("RGBA"))
    with Image.open(np_) as in_:
        ren = np.asarray(in_.convert("RGB"))
    fg = ref[:, :, 3] > 128
    if not fg.any():
        return None
    ys, xs = np.nonzero(fg)
    ry0, ry1, rx0, rx1 = ys.min(), ys.max(), xs.min(), xs.max()
    # Crop reference to foreground bbox and resize to match render foreground bbox
    bg_rgb = np.median(ren[8:38, 8:38].reshape(-1, 3), axis=0)
    rfg = np.linalg.norm(ren.astype(np.float32) - bg_rgb[None, None, :], axis=2) > 12.0
    if not rfg.any():
        return None
    rys, rxs = np.nonzero(rfg)
    r_crop = ren[rys.min() : rys.max() + 1, rxs.min() : rxs.max() + 1]
    a_crop = ref[ry0 : ry1 + 1, rx0 : rx1 + 1, :3]
    m_crop = fg[ry0 : ry1 + 1, rx0 : rx1 + 1]
    sz = (256, 256)
    a_rs = cv2.cvtColor(cv2.resize(a_crop, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_rs = cv2.cvtColor(cv2.resize(r_crop, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    m_rs = cv2.resize(m_crop.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    if int(np.sum(m_rs)) < 256:
        return None
    x, y = a_rs[m_rs], b_rs[m_rs]
    mu_x, mu_y = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    cxy = float(((x - mu_x) * (y - mu_y)).mean())
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * cxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2))
    return round(float(ssim), 4)


def _snapshot_immutable_hashes() -> dict[str, str]:
    """Capture SHA-256 hashes of all immutable masters, prior milestone GLBs, showcase & settings."""
    targets = [
        PROJECTS["drake"] / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb",
        PROJECTS["scout"] / r"assemblies\asm_ee2733675f4e_assembled_master.glb",
        PROJECTS["chest"] / r"assemblies\treasure_chest_modular.glb",
        PROJECTS["chest"] / r"assemblies\chest_swap1_orig.glb",
        PROJECTS["drake"] / r"exports\phase5a2_1_v01\Drake_C2_70k_PBR_4K_v5a2_1.glb",
        PROJECTS["scout"] / r"exports\phase5a2_1_v01\Scout_48k_PBR_2K_v5a2_1.glb",
        PROJECTS["chest"] / r"exports\phase5a2_1_v01\Treasure_Chest_12k_Aligned_PBR_2K_v5a2_1.glb",
        SHOWCASE_5A2_DIR / "showcase.tscn",
        SETTINGS_PATH,
    ]
    return {str(p): compute_file_sha256(p) for p in targets if p.exists()}


def _render_bl(
    bridge: BlenderBridge,
    glb: Path,
    out_dir: Path,
    mode: str,
    views: list[str],
    res: int,
    *,
    prefix: str = "",
    lighting_env: str = "neutral_calibrated",
    bc: str = "",
    nrm: str = "",
    orm: str = "",
    ov: str = "",
    per_obj: dict[str, dict[str, str]] | None = None,
    closeups: list[dict[str, Any]] | None = None,
    art: dict[str, Any] | None = None,
    fmin: list[float] | None = None,
    fmax: list[float] | None = None,
    swatches: bool = False,
    normal_strength: float = 1.0,
    ao_preview_strength: float = 0.0,
    use_normal_map: bool = True,
    use_orm_map: bool = True,
    specular_ior_level: float = 0.5,
) -> dict[str, Any]:
    return bridge.execute_tool(
        "render_texture_proof_views",
        {
            "glb_path": str(glb),
            "output_dir": str(out_dir),
            "mode": mode,
            "lighting_env": lighting_env,
            "views": views,
            "resolution": int(res),
            "base_color_map_path": bc,
            "normal_map_path": nrm,
            "orm_map_path": orm,
            "overlay_map_path": ov,
            "per_object_maps": per_obj,
            "closeup_regions": closeups,
            "articulation_overrides": art,
            "fixed_bbox_min": fmin,
            "fixed_bbox_max": fmax,
            "file_prefix": prefix,
            "include_calibration_swatches": bool(swatches),
            "normal_strength": float(normal_strength),
            "ao_preview_strength": float(ao_preview_strength),
            "use_normal_map": bool(use_normal_map),
            "use_orm_map": bool(use_orm_map),
            "specular_ior_level": float(specular_ior_level),
        },
        timeout=300.0,
    )


def _ensure_scout_r1(bridge: BlenderBridge, pipe: Phase5A2Pipeline, cfg: EvalConfig, eval_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proj = PROJECTS["scout"]
    uv_glb = proj / r"textures\phase5a1_v01\uv_2k\scout_48k_uv.glb"
    bm = json.loads((proj / r"textures\phase5a2_1_v01\bakes_clean_2k\bake_clean_manifest.json").read_text(encoding="utf-8"))
    comp_bake = bm["components"][0]
    out_root = proj / "textures" / cfg.tag / "scout_48k_2k"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_glb = proj / "exports" / cfg.tag / f"Scout_48k_PBR_2K_{cfg.tag}.glb"
    exp_glb.parent.mkdir(parents=True, exist_ok=True)

    # Reuse clean 5A.2.1 projection domain renders if present (stage cache!)
    prev_cams = proj / r"textures\phase5a2_1_v01\scout_48k_2k\_proj_cams"
    cams_dir = prev_cams if (prev_cams / "global" / "cameras.json").exists() and (prev_cams / "head" / "cameras.json").exists() else (out_root / "_proj_cams")
    prev_f32 = proj / r"textures\phase5a2_1_v01\scout_48k_2k\_f32_cache"

    head_plane = PlaneDomain(
        origin=[0.0, 0.0, 0.774], normal=[0.0, 0.0, 1.0], keep_side="positive",
        collar_width=0.032,
        exclude_aabbs=[{"min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 0.766]}],
        keep_primary_island_only=True,
    )
    all_views = [
        ReferenceViewSpec(view_name="front", image_path=_find_ref(proj, "references/originals", "*_Scout_Front.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="back", image_path=_find_ref(proj, "references/originals", "*_Scout_Back.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="left", image_path=_find_ref(proj, "references/originals", "*_Scout_Left.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="right", image_path=_find_ref(proj, "references/originals", "*_Scout_Right.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="front", image_path=_find_ref(proj, "components/comp_b63a0f07638f/refs/dedicated", "*_ScoutHead_Front.png"), priority="dedicated", domain_id="head", component_domain=head_plane, weight_multiplier=1.6),
        ReferenceViewSpec(view_name="back", image_path=_find_ref(proj, "components/comp_b63a0f07638f/refs/dedicated", "*_ScoutHead_Back.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="left", image_path=_find_ref(proj, "components/comp_b63a0f07638f/refs/dedicated", "*_ScoutHead_Left.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="right", image_path=_find_ref(proj, "components/comp_b63a0f07638f/refs/dedicated", "*_ScoutHead_Right.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
    ]
    style_cfg = StylizedMaterialConfig(
        style_mode="stylized",
        ao_policy="reference_projected",
        ao_observed_strength=0.18,
        ao_unseen_strength=0.60,
        ao_floor=0.64,
        normal_strength=0.72,
        shadow_lift_floor_l=18.0,
        max_metallic_cap=0.86,
        min_dielectric_roughness=0.50,
        enable_auto_zone_inference=True,
        asset_hint="organic_character",
    )
    # Zero hardcoded bounding boxes or RGB prototypes!
    zcfg = MaterialZoneConfig(asset_name="Scout_Human_R1", default_preset_id="cloth_fabric", style_config=style_cfg, min_region_px=48)
    pcfg = ProjectionConfig(
        views=all_views,
        render_resolution=1024,
        silhouette_erode_px=3,
        max_silhouette_snap_px=5,
        depth_tolerance_ratio=0.012,
        min_ndotv=0.14,
        angle_power=3.6,
        enable_color_balancing=True,
        delight_specular_strength=0.45,
        delight_ao_strength=0.30,
        delight_directional_strength=0.18,
        projection_mode="dominant_view",
        dominant_sharpness=14.0,
        dominant_secondary_ratio=0.74,
        max_secondary_de=14.0,
        use_edge_aware_registration=True,
        use_analytical_uv_raster=True,
        primary_view_name="front",
        primary_view_preservation=True,
        primary_ownership_min_ndotv=0.28,
        primary_transition_width=0.14,
        primary_disagreement_reject_de=12.0,
        seam_gradient_avoidance=0.40,
        enable_dis_flow_registration=bool(cfg.enable_dis_flow),
    )

    cams, bbox_diag = pipe.render_projection_domains(uv_glb, cams_dir, pcfg)

    # Diagnostics: Eye sockets + fused hands (read-only)
    eye_diag = analyze_eye_sockets(uv_glb, ([-0.075, -0.15, 0.85], [0.075, -0.05, 0.915]), species_hint="human")
    hand_r_diag = analyze_hand_geometry(uv_glb, ([-0.52, -0.15, -0.16], [-0.36, 0.08, 0.10]), side="right")
    hand_l_diag = analyze_hand_geometry(uv_glb, ([0.36, -0.15, -0.16], [0.52, 0.08, 0.10]), side="left")

    # Stage cache for Scout texturing
    cache_key = compute_r1_stage_cache_key(
        stage_name="scout_texture",
        inputs_sha256={"uv_glb": compute_file_sha256(uv_glb), "ao": compute_file_sha256(comp_bake["maps"]["ao"])},
        config_dict={"proj": pcfg.model_dump(mode="json"), "style": style_cfg.model_dump(mode="json")},
        algo_version=ALGO_VERSION,
    )
    cache_manifest = out_root / "r1_stage_cache.json"
    cached = load_cached_stage_result(cache_manifest, cache_key, required_files_keys=("maps",)) if cfg.use_cache else None
    cache_hit = False
    if cached is not None:
        comp_dict = cached["component"]
        maps_out = cached["maps"]
        cache_hit = True
    else:
        res = pipe.texture_component(
            component_name=comp_bake["component_name"], uv_proxy_glb_path=uv_glb, baked_maps=comp_bake["maps"],
            output_dir=out_root, projection_config=pcfg, zone_config=zcfg,
            cameras_by_domain=cams, bbox_diag=bbox_diag, resolution=2048, padding_px=8,
            return_stage_albedos=True, shared_f32_cache_dir=prev_f32 if prev_f32.exists() else None,
        )
        comp_dict = res.model_dump(mode="json")
        maps_out = res.maps
        save_stage_cache_manifest(cache_manifest, cache_key, {"component": comp_dict, "maps": maps_out})

    # Optional DIS optical flow A/B test (saved cleanly alongside, never overwrites main R1!)
    dis_res_maps = None
    if "render" in cfg.stages:
        pcfg_dis = pcfg.model_copy(deep=True)
        pcfg_dis.enable_dis_flow_registration = True
        dis_dir = out_root / "_ab_dis_flow"
        res_dis = pipe.texture_component(
            component_name=comp_bake["component_name"], uv_proxy_glb_path=uv_glb, baked_maps=comp_bake["maps"],
            output_dir=dis_dir, projection_config=pcfg_dis, zone_config=zcfg,
            cameras_by_domain=cams, bbox_diag=bbox_diag, resolution=2048, padding_px=8,
            shared_f32_cache_dir=prev_f32 if prev_f32.exists() else None,
        )
        dis_res_maps = res_dis.maps
        comp_dict["dis_flow_ab_reg"] = res_dis.coverage.per_view_registration

    pipe.export_pbr_glb(
        uv_glb, exp_glb,
        {"*": {
            "base_color": maps_out["base_color"],
            "normal_tangent": maps_out["normal_tangent"],
            "orm": maps_out["orm"],
            "normal_strength": style_cfg.normal_strength,
            "specular_ior_level": 0.36,
            "material_name": "Mat_Scout_R1_PBR",
        }},
        expected_components=["Assembled_head"], run_godot_verify=False,
    )

    # Renders & Controlled A-F Lighting/AO Ablation
    rdir = eval_dir / "renders" / "scout"
    cu_face = [{"name": "face", "bbox_min": [-0.14, -0.18, 0.74], "bbox_max": [0.14, 0.12, 1.02], "views": ["front", "front_left_3q", "front_right_3q", "left"], "margin": 1.24}]
    cu_eyes = [{"name": "eyes_mouth", "bbox_min": [-0.085, -0.16, 0.81], "bbox_max": [0.085, -0.02, 0.94], "views": ["front"], "margin": 1.20}]
    cu_hand = [{"name": "hand_r", "bbox_min": [-0.54, -0.16, -0.18], "bbox_max": [-0.34, 0.10, 0.14], "views": ["front", "front_right_3q"], "margin": 1.22}]
    cu_neck = [{"name": "neck", "bbox_min": [-0.18, -0.20, 0.60], "bbox_max": [0.18, 0.16, 0.84], "views": ["front", "left"], "margin": 1.26}]

    old_s = proj / r"textures\phase5a2_1_v01\scout_48k_2k"
    old_n = comp_bake["maps"]["normal_tangent"]
    renders: dict[str, Any] = {}
    if "ablation" in cfg.stages or "render" in cfg.stages:
        r_ref = _render_bl(bridge, uv_glb, rdir / "A_unlit", "base_color_only", ["front"], 768, prefix="A", bc=str(old_s / "base_color.png"), closeups=cu_face)
        fbmin, fbmax = r_ref["bbox_min"], r_ref["bbox_max"]
        r_b = _render_bl(bridge, uv_glb, rdir / "B_lit_bc", "pbr_shaded", ["front"], 768, prefix="B", bc=str(old_s / "base_color.png"), use_normal_map=False, use_orm_map=False, fmin=fbmin, fmax=fbmax, closeups=cu_face)
        r_c = _render_bl(bridge, uv_glb, rdir / "C_lit_nrm", "pbr_shaded", ["front"], 768, prefix="C", bc=str(old_s / "base_color.png"), nrm=old_n, use_normal_map=True, use_orm_map=False, normal_strength=1.0, fmin=fbmin, fmax=fbmax, closeups=cu_face)
        r_d = _render_bl(bridge, uv_glb, rdir / "D_lit_ao", "pbr_shaded", ["front"], 768, prefix="D", bc=str(old_s / "base_color.png"), orm=str(old_s / "orm.png"), use_normal_map=False, use_orm_map=True, ao_preview_strength=0.65, fmin=fbmin, fmax=fbmax, closeups=cu_face)
        r_e = _render_bl(bridge, uv_glb, rdir / "E_5a2_1_full", "pbr_shaded", ["front", "front_left_3q"], 768, prefix="E", bc=str(old_s / "base_color.png"), nrm=old_n, orm=str(old_s / "orm.png"), normal_strength=1.0, ao_preview_strength=0.65, fmin=fbmin, fmax=fbmax, closeups=cu_face + cu_eyes)
        r_f = _render_bl(
            bridge, uv_glb, rdir / "F_r1_full", "pbr_shaded",
            ["front", "back", "left", "right", "front_left_3q", "front_right_3q", "rear_left_3q", "elevated_3q", "low_angle_3q", "gameplay_distance"],
            896, prefix="F", bc=maps_out["base_color"], nrm=maps_out["normal_tangent"], orm=maps_out["orm"],
            normal_strength=style_cfg.normal_strength, ao_preview_strength=0.0, specular_ior_level=0.36,
            closeups=cu_face + cu_eyes + cu_hand + cu_neck, fmin=fbmin, fmax=fbmax, swatches=True,
        )
        r_f_bc = _render_bl(bridge, uv_glb, rdir / "F_r1_bc", "base_color_only", ["front"], 768, prefix="Fbc", bc=maps_out["base_color"], closeups=cu_face, fmin=fbmin, fmax=fbmax)
        r_zones = _render_bl(bridge, uv_glb, rdir / "F_zones", "texture_overlay", ["front", "front_left_3q"], 640, prefix="Z", ov=maps_out["material_zones"], fmin=fbmin, fmax=fbmax)
        r_dis = None
        if dis_res_maps is not None:
            r_dis = _render_bl(
                bridge, uv_glb, rdir / "F_dis_ab", "pbr_shaded", ["front"], 768, prefix="DIS",
                bc=dis_res_maps["base_color"], nrm=dis_res_maps["normal_tangent"], orm=dis_res_maps["orm"],
                normal_strength=style_cfg.normal_strength, specular_ior_level=0.36, closeups=cu_face, fmin=fbmin, fmax=fbmax,
            )
        renders = {
            "A": r_ref["renders"], "B": r_b["renders"], "C": r_c["renders"],
            "D": r_d["renders"], "E": r_e["renders"], "F": r_f["renders"],
            "F_bc": r_f_bc["renders"], "zones": r_zones["renders"],
            "DIS": r_dis["renders"] if r_dis else {},
        }

    return {
        "component": comp_dict,
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "cache_hit": cache_hit,
        "eye_socket_analysis": eye_diag.model_dump(mode="json"),
        "hand_diagnostics": {"right": hand_r_diag.model_dump(mode="json"), "left": hand_l_diag.model_dump(mode="json")},
        "refs": {"front": all_views[0].image_path, "head_front": all_views[4].image_path, "head_left": all_views[6].image_path},
        "renders": renders,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _ensure_drake_r1(bridge: BlenderBridge, pipe: Phase5A2Pipeline, cfg: EvalConfig, eval_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proj = PROJECTS["drake"]
    uv_glb = proj / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"
    bm = json.loads((proj / r"textures\phase5a2_1_v01\bakes_clean_4k\bake_clean_manifest.json").read_text(encoding="utf-8"))
    comp_bake = bm["components"][0]
    out_root = proj / "textures" / cfg.tag / "drake_70k_4k"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_glb = proj / "exports" / cfg.tag / f"Drake_C2_70k_PBR_4K_{cfg.tag}.glb"
    exp_glb.parent.mkdir(parents=True, exist_ok=True)

    prev_cams = proj / r"textures\phase5a2_1_v01\drake_70k_4k\_proj_cams"
    cams_dir = prev_cams if (prev_cams / "global" / "cameras.json").exists() and (prev_cams / "head" / "cameras.json").exists() else (out_root / "_proj_cams")
    prev_f32 = proj / r"textures\phase5a2_1_v01\drake_70k_4k\_f32_cache"

    d_asm = json.loads((proj / r"assemblies\asm_4c9feac5cf8d.json").read_text(encoding="utf-8"))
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
        ReferenceViewSpec(view_name="front", image_path=_find_ref(proj, "references/originals", "*_Drake_Front.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="back", image_path=_find_ref(proj, "references/originals", "*_Drake_Back.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="left", image_path=_find_ref(proj, "references/originals", "*_Drake_Left.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="right", image_path=_find_ref(proj, "references/originals", "*_Drake_Right.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="front", image_path=_find_ref(proj, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Front.png"), priority="dedicated", domain_id="head", component_domain=head_plane, weight_multiplier=1.6),
        ReferenceViewSpec(view_name="back", image_path=_find_ref(proj, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Back.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="left", image_path=_find_ref(proj, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Left.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
        ReferenceViewSpec(view_name="right", image_path=_find_ref(proj, "components/comp_d7339e554c7d/refs/dedicated", "Drake_Right.png"), priority="dedicated", domain_id="head", component_domain=head_plane),
    ]
    style_cfg = StylizedMaterialConfig(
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
    # ZERO hardcoded bounding boxes or RGB tables!
    zcfg = MaterialZoneConfig(asset_name="Drake_C2_R1", default_preset_id="reptilian_scales", style_config=style_cfg, min_region_px=64)
    pcfg = ProjectionConfig(
        views=views,
        render_resolution=1024,
        silhouette_erode_px=3,
        max_silhouette_snap_px=6,
        depth_tolerance_ratio=0.012,
        min_ndotv=0.14,
        angle_power=3.4,
        enable_color_balancing=True,
        delight_specular_strength=0.68,
        delight_ao_strength=0.28,
        delight_directional_strength=0.18,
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
        enable_dis_flow_registration=bool(cfg.enable_dis_flow),
    )
    cams, bbox_diag = pipe.render_projection_domains(uv_glb, cams_dir, pcfg)

    cache_key = compute_r1_stage_cache_key(
        stage_name="drake_texture",
        inputs_sha256={"uv_glb": compute_file_sha256(uv_glb), "ao": compute_file_sha256(comp_bake["maps"]["ao"])},
        config_dict={"proj": pcfg.model_dump(mode="json"), "style": style_cfg.model_dump(mode="json")},
        algo_version=ALGO_VERSION,
    )
    cache_manifest = out_root / "r1_stage_cache.json"
    cached = load_cached_stage_result(cache_manifest, cache_key, required_files_keys=("maps",)) if cfg.use_cache else None
    cache_hit = False
    if cached is not None:
        comp_dict = cached["component"]
        maps_out = cached["maps"]
        cache_hit = True
    else:
        res = pipe.texture_component(
            component_name=comp_bake["component_name"], uv_proxy_glb_path=uv_glb, baked_maps=comp_bake["maps"],
            output_dir=out_root, projection_config=pcfg, zone_config=zcfg,
            cameras_by_domain=cams, bbox_diag=bbox_diag, resolution=4096, padding_px=16,
            shared_f32_cache_dir=prev_f32 if prev_f32.exists() else None,
        )
        comp_dict = res.model_dump(mode="json")
        maps_out = res.maps
        save_stage_cache_manifest(cache_manifest, cache_key, {"component": comp_dict, "maps": maps_out})

    # Procedural Eye Socket Analysis & Non-Destructive Eyeball Test GLB
    eye_diag = analyze_eye_sockets(uv_glb, ([-0.18, -0.78, 0.72], [0.18, -0.42, 0.92]), species_hint="creature_amber")
    eye_iris = sample_iris_color_from_ref(views[4].image_path, [238, 132, 22])
    eye_test_glb = out_root / "drake_70k_with_eyes.glb"
    eye_attach_info: dict[str, Any] = {"attempted": False, "iris_rgb": eye_iris}
    eye_tex_maps: dict[str, str] = {}
    if eye_diag.can_insert_cleanly and eye_diag.left and eye_diag.right:
        # Seat small glossy creature eyeballs gently inside the orbital pockets
        ey_cfg = ProceduralEyeConfig(
            species_preset="reptilian_slit",
            left_center_bl=[eye_diag.left.center_bl[0], eye_diag.left.center_bl[1] - 0.004, eye_diag.left.center_bl[2]],
            right_center_bl=[eye_diag.right.center_bl[0], eye_diag.right.center_bl[1] - 0.004, eye_diag.right.center_bl[2]],
            radius=max(0.014, min(0.024, eye_diag.recommended_radius * 0.72)),
            yaw_outward_deg=26.0,
            iris_rgb=eye_iris,
            iris_outer_rgb=[max(0, int(eye_iris[0] * 0.68)), max(0, int(eye_iris[1] * 0.42)), max(0, int(eye_iris[2] * 0.45))],
            pupil_shape="vertical_slit",
            cornea_roughness=0.08,
        )
        eye_attach_info = attach_procedural_eyes_to_glb(uv_glb, eye_test_glb, ey_cfg, out_root / "_eye_tex")
        eye_attach_info["attempted"] = True
        eye_attach_info["config"] = ey_cfg.model_dump(mode="json")
        eye_tex_maps = eye_attach_info["textures"]

    # Export main R1 GLB (projected eyes, zero clipping risk unless visually promoted!)
    pipe.export_pbr_glb(
        uv_glb, exp_glb,
        {"*": {
            "base_color": maps_out["base_color"],
            "normal_tangent": maps_out["normal_tangent"],
            "orm": maps_out["orm"],
            "normal_strength": style_cfg.normal_strength,
            "specular_ior_level": 0.44,
            "material_name": "Mat_Drake_R1_PBR",
        }},
        expected_components=["Assembled_head"], run_godot_verify=False,
    )

    # Also export eye-inserted variant GLB for side-by-side inspection
    exp_eyes_glb = proj / "exports" / cfg.tag / f"Drake_C2_70k_EyesTest_4K_{cfg.tag}.glb"
    if eye_attach_info.get("attempted") and eye_test_glb.exists():
        pipe.export_pbr_glb(
            eye_test_glb, exp_eyes_glb,
            {
                "Eye_Left": {**eye_tex_maps, "normal_strength": 0.5, "specular_ior_level": 0.75, "material_name": "Mat_Drake_Eye_L"},
                "Eye_Right": {**eye_tex_maps, "normal_strength": 0.5, "specular_ior_level": 0.75, "material_name": "Mat_Drake_Eye_R"},
                "*": {
                    "base_color": maps_out["base_color"],
                    "normal_tangent": maps_out["normal_tangent"],
                    "orm": maps_out["orm"],
                    "normal_strength": style_cfg.normal_strength,
                    "specular_ior_level": 0.44,
                    "material_name": "Mat_Drake_R1_PBR",
                },
            },
            run_godot_verify=False,
        )

    ddir = eval_dir / "renders" / "drake"
    cu_face = [{"name": "face", "bbox_min": [-0.30, -0.82, 0.56], "bbox_max": [0.30, -0.22, 1.18], "views": ["front", "front_left_3q"], "margin": 1.24}]
    cu_eyes = [{"name": "eyes", "bbox_min": [-0.22, -0.78, 0.68], "bbox_max": [0.22, -0.45, 0.96], "views": ["front"], "margin": 1.20}]
    cu_armor = [{"name": "armor", "bbox_min": [-0.08, -0.46, 0.14], "bbox_max": [0.62, 0.30, 0.68], "views": ["front", "left"], "margin": 1.22}]
    cu_neck = [{"name": "neck", "bbox_min": [-0.30, -0.62, 0.38], "bbox_max": [0.30, -0.05, 0.78], "views": ["left"], "margin": 1.26}]
    cu_claws = [{"name": "claws", "bbox_min": [0.34, -0.35, -0.62], "bbox_max": [0.85, 0.25, -0.10], "views": ["front"], "margin": 1.25}]

    renders: dict[str, Any] = {}
    if "render" in cfg.stages:
        old_d = proj / r"textures\phase5a2_1_v01\drake_70k_4k"
        old_n = comp_bake["maps"]["normal_tangent"]
        r_old = _render_bl(bridge, uv_glb, ddir / "prev_5a2_1", "pbr_shaded", ["front", "back"], 768, prefix="old", bc=str(old_d / "base_color.png"), nrm=old_n, orm=str(old_d / "orm.png"), normal_strength=1.0, closeups=cu_face + cu_eyes + cu_armor)
        fbmin, fbmax = r_old["bbox_min"], r_old["bbox_max"]
        r_new = _render_bl(
            bridge, uv_glb, ddir / "r1_full", "pbr_shaded",
            ["front", "back", "left", "right", "front_left_3q", "front_right_3q", "rear_left_3q", "elevated_3q", "low_angle_3q", "gameplay_distance"],
            896, prefix="r1", bc=maps_out["base_color"], nrm=maps_out["normal_tangent"], orm=maps_out["orm"],
            normal_strength=style_cfg.normal_strength, specular_ior_level=0.44,
            closeups=cu_face + cu_eyes + cu_armor + cu_neck + cu_claws, fmin=fbmin, fmax=fbmax, swatches=True,
        )
        r_zones = _render_bl(bridge, uv_glb, ddir / "r1_zones", "texture_overlay", ["front", "left"], 640, prefix="Z", ov=maps_out["material_zones"], fmin=fbmin, fmax=fbmax)
        r_eyes = {}
        if eye_attach_info.get("attempted") and eye_test_glb.exists():
            pm = {
                "Eye_Left": {**eye_tex_maps, "normal_strength": 0.5, "specular_ior_level": 0.75},
                "Eye_Right": {**eye_tex_maps, "normal_strength": 0.5, "specular_ior_level": 0.75},
                "*": {"base_color": maps_out["base_color"], "normal_tangent": maps_out["normal_tangent"], "orm": maps_out["orm"], "normal_strength": style_cfg.normal_strength, "specular_ior_level": 0.44},
            }
            r_eyes = _render_bl(bridge, eye_test_glb, ddir / "r1_eyes_test", "pbr_shaded", ["front"], 768, prefix="ey", per_obj=pm, closeups=cu_face + cu_eyes, fmin=fbmin, fmax=fbmax)["renders"]
        renders = {"old": r_old["renders"], "r1": r_new["renders"], "zones": r_zones["renders"], "eyes_test": r_eyes}

    return {
        "component": comp_dict,
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "exported_eyes_test_glb": str(exp_eyes_glb) if exp_eyes_glb.exists() else "",
        "cache_hit": cache_hit,
        "eye_socket_analysis": eye_diag.model_dump(mode="json"),
        "eye_attach": eye_attach_info,
        "refs": {"front": views[0].image_path, "head_front": views[4].image_path},
        "renders": renders,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _ensure_chest_r1(bridge: BlenderBridge, pipe: Phase5A2Pipeline, cfg: EvalConfig, eval_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    proj = PROJECTS["chest"]
    out_root = proj / "textures" / cfg.tag / "chest_aligned_2k"
    out_root.mkdir(parents=True, exist_ok=True)
    uv_glb = proj / r"textures\phase5a2_1_v01\chest_uv_aligned.glb"
    bm = json.loads((proj / r"textures\phase5a2_1_v01\bakes_clean_2k\bake_clean_manifest.json").read_text(encoding="utf-8"))
    exp_glb = proj / "exports" / cfg.tag / f"Treasure_Chest_12k_PBR_2K_{cfg.tag}.glb"
    exp_swap_glb = proj / "exports" / cfg.tag / f"Treasure_Chest_12k_OrigLockSwap_PBR_2K_{cfg.tag}.glb"
    exp_glb.parent.mkdir(parents=True, exist_ok=True)

    views = [
        ReferenceViewSpec(view_name="front", image_path=_find_ref(proj, "references/originals", "*_Chest_Front.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="back", image_path=_find_ref(proj, "references/originals", "*_Chest_Back.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="left", image_path=_find_ref(proj, "references/originals", "*_Chest_Left.png"), priority="global", domain_id="global"),
        ReferenceViewSpec(view_name="right", image_path=_find_ref(proj, "references/originals", "*_Chest_Right.png"), priority="global", domain_id="global"),
    ]

    # CRITICAL R1: Render FRESH depth-aware occluder_mask for Front_Lock (fixes back-wall diamond bug!)
    pcfg_host = ProjectionConfig(
        views=views,
        render_resolution=1024,
        silhouette_erode_px=2,
        max_silhouette_snap_px=8,
        min_ndotv=0.12,
        angle_power=2.8,
        enable_color_balancing=True,
        enable_symmetry_fill=False,
        delight_ao_strength=0.22,
        delight_specular_strength=0.45,
        delight_directional_strength=0.14,
        projection_mode="dominant_view",
        dominant_sharpness=10.0,
        dominant_secondary_ratio=0.68,
        max_secondary_de=18.0,
        use_edge_aware_registration=True,
        use_analytical_uv_raster=True,
        primary_view_name="front",
        primary_view_preservation=True,
        primary_ownership_min_ndotv=0.22,
        primary_transition_width=0.12,
        primary_disagreement_reject_de=18.0,
        occluder_objects=["Front_Lock"],
        occluder_dilate_px=12,
    )
    pcfg_lock = pcfg_host.model_copy(deep=True)
    pcfg_lock.occluder_objects = []

    cams_host, diag_host = pipe.render_projection_domains(uv_glb, out_root / "_proj_cams_host_depth_occ", pcfg_host, occluder_objects=["Front_Lock"])
    # Reuse lock domain renders from 5A.2.1 if present
    prev_lock_cams = proj / r"textures\phase5a2_1_v01\chest_aligned_2k\_proj_cams_lock"
    lock_cams_dir = prev_lock_cams if (prev_lock_cams / "global" / "cameras.json").exists() else (out_root / "_proj_cams_lock")
    cams_lock, diag_lock = pipe.render_projection_domains(uv_glb, lock_cams_dir, pcfg_lock)

    style_cfg = StylizedMaterialConfig(
        style_mode="stylized",
        ao_policy="reference_projected",
        ao_observed_strength=0.16,
        ao_unseen_strength=0.58,
        ao_floor=0.62,
        normal_strength=0.78,
        shadow_lift_floor_l=18.0,
        max_metallic_cap=0.86,
        min_dielectric_roughness=0.52,
        enable_auto_zone_inference=True,
        asset_hint="hard_surface_prop",
    )

    per_comp: dict[str, Any] = {}
    per_obj_tex: dict[str, dict[str, str]] = {}
    for cb in bm["components"]:
        cname = cb["component_name"]
        tok = cname.replace(".", "_")
        is_lock = "lock" in cname.lower()
        # ZERO hardcoded bounding boxes or RGB tables — purely unsupervised Stylized Material Mode!
        # Only declare a generic unseen-only procedural wood interior policy for wooden prop boxes/lids.
        unseen_zones = []
        if not is_lock:
            unseen_zones = [
                MaterialZoneSpec(
                    zone_id="unseen_interior_wood",
                    label="Interior Wood (Procedural Unseen Fill)",
                    preset_id="wood",
                    require_unseen_only=True,
                    unseen_fill_strategy="procedural_wood",
                    display_color_rgb=[168, 98, 202],
                    priority=80,
                )
            ]
        zcfg = MaterialZoneConfig(
            asset_name=f"Chest_{tok}_R1",
            default_preset_id="painted_metal" if is_lock else "wood",
            zones=unseen_zones,
            style_config=style_cfg,
            min_region_px=48,
        )
        comp_out = out_root / tok
        prev_f32 = proj / r"textures\phase5a2_1_v01\chest_aligned_2k" / tok / "_f32_cache"
        cres = pipe.texture_component(
            component_name=cname, uv_proxy_glb_path=uv_glb, baked_maps=cb["maps"],
            output_dir=comp_out, projection_config=pcfg_lock if is_lock else pcfg_host,
            zone_config=zcfg, cameras_by_domain=cams_lock if is_lock else cams_host,
            bbox_diag=diag_lock if is_lock else diag_host, resolution=2048, padding_px=8,
            shared_f32_cache_dir=prev_f32 if prev_f32.exists() else None,
        )
        per_comp[cname] = cres.model_dump(mode="json")
        base_k = cname.split(".")[0]
        per_obj_tex[base_k] = {
            "base_color": cres.maps["base_color"],
            "normal_tangent": cres.maps["normal_tangent"],
            "orm": cres.maps["orm"],
            "normal_strength": style_cfg.normal_strength,
            "specular_ior_level": 0.36 if not is_lock else 0.48,
            "material_name": f"Mat_{tok}_R1_PBR",
        }

    # Record box & lid texture SHA-256 BEFORE lock swap to prove swap isolation!
    box_key = next(k for k in per_obj_tex if "root_treasure" in k.lower())
    lid_key = next(k for k in per_obj_tex if "lid" in k.lower())
    pre_swap_hashes = {
        "box_bc": compute_file_sha256(per_obj_tex[box_key]["base_color"]),
        "box_orm": compute_file_sha256(per_obj_tex[box_key]["orm"]),
        "lid_bc": compute_file_sha256(per_obj_tex[lid_key]["base_color"]),
        "lid_orm": compute_file_sha256(per_obj_tex[lid_key]["orm"]),
    }

    pipe.export_pbr_glb(
        uv_glb, exp_glb, per_obj_tex,
        expected_sockets=["Socket_lock", "Socket_lid_hinge"],
        expected_components=["Root_Treasure_Chest_45B", "Chest_Lid", "Front_Lock"],
        run_godot_verify=False,
    )

    # Lock swap (reuses aligned original lock, ZERO regeneration of box or lid!)
    swap_aligned = proj / r"textures\phase5a2_1_v01\chest_aligned_2k\chest_orig_lock_aligned.glb"
    sw_lock_dir = out_root / "orig_lock_tex"
    sw_lock_dir.mkdir(exist_ok=True)
    sl_bc, sl_orm, sl_nrm = sw_lock_dir / "bc.png", sw_lock_dir / "orm.png", sw_lock_dir / "nrm.png"
    Image.fromarray(np.full((512, 512, 3), (192, 152, 82), dtype=np.uint8)).save(sl_bc)
    Image.fromarray(np.full((512, 512, 3), (235, 86, 218), dtype=np.uint8)).save(sl_orm)
    Image.fromarray(np.full((512, 512, 3), (128, 128, 255), dtype=np.uint8)).save(sl_nrm)
    swap_tex = dict(per_obj_tex)
    swap_tex["Front_Lock"] = {"base_color": str(sl_bc), "normal_tangent": str(sl_nrm), "orm": str(sl_orm), "normal_strength": 0.6, "material_name": "Mat_OrigLock_Brass_R1"}
    if swap_aligned.exists():
        pipe.export_pbr_glb(swap_aligned, exp_swap_glb, swap_tex, run_godot_verify=False)

    post_swap_hashes = {
        "box_bc": compute_file_sha256(per_obj_tex[box_key]["base_color"]),
        "box_orm": compute_file_sha256(per_obj_tex[box_key]["orm"]),
        "lid_bc": compute_file_sha256(per_obj_tex[lid_key]["base_color"]),
        "lid_orm": compute_file_sha256(per_obj_tex[lid_key]["orm"]),
    }
    swap_isolation_ok = (pre_swap_hashes == post_swap_hashes)

    # Variants: hidden & detached lock
    hid_glb = export_detached_or_hidden_variant(uv_glb, out_root / "chest_lock_hidden.glb", hide_nodes=["Front_Lock"])
    det_glb = export_detached_or_hidden_variant(uv_glb, out_root / "chest_lock_detached.glb", detach_offsets={"Front_Lock": [0.0, 0.0, 0.48]})

    cdir = eval_dir / "renders" / "chest"
    renders: dict[str, Any] = {}
    if "render" in cfg.stages:
        old_root = proj / r"textures\phase5a2_1_v01\chest_aligned_2k"
        old_map = {
            cb["component_name"].split(".")[0]: {
                "base_color": str(old_root / cb["component_name"].replace(".", "_") / "base_color.png"),
                "normal_tangent": cb["maps"]["normal_tangent"],
                "orm": str(old_root / cb["component_name"].replace(".", "_") / "orm.png"),
                "normal_strength": 1.0,
            }
            for cb in bm["components"]
        }
        r_old = _render_bl(bridge, uv_glb, cdir / "prev_5a2_1", "pbr_shaded", ["front", "back", "front_left_3q"], 768, prefix="old", per_obj=old_map)
        fbmin, fbmax = r_old["bbox_min"], r_old["bbox_max"]
        r_closed = _render_bl(bridge, uv_glb, cdir / "r1_closed", "pbr_shaded", ["front", "back", "left", "right", "front_left_3q", "rear_left_3q", "elevated_3q", "low_angle_3q", "gameplay_distance"], 768, prefix="r1", per_obj=per_obj_tex, fmin=fbmin, fmax=fbmax, swatches=True)
        r_open70 = _render_bl(bridge, uv_glb, cdir / "r1_open70", "pbr_shaded", ["front_left_3q"], 768, prefix="op", per_obj=per_obj_tex, art={"Chest_Lid": {"euler_deg": [-70.0, 0.0, 0.0], "pivot": [0.0, 0.76, 0.065]}}, fmin=fbmin, fmax=fbmax)
        r_hid = _render_bl(bridge, hid_glb, cdir / "r1_hidden", "pbr_shaded", ["front", "front_left_3q"], 768, prefix="lh", per_obj={k: v for k, v in per_obj_tex.items() if "lock" not in k.lower()}, fmin=fbmin, fmax=fbmax)
        r_det = _render_bl(bridge, det_glb, cdir / "r1_detached", "pbr_shaded", ["front_left_3q"], 768, prefix="ld", per_obj=per_obj_tex, fmin=fbmin, fmax=fbmax)
        r_swap = _render_bl(bridge, swap_aligned, cdir / "r1_swap", "pbr_shaded", ["front", "front_left_3q"], 768, prefix="sw", per_obj=swap_tex, fmin=fbmin, fmax=fbmax) if swap_aligned.exists() else {"renders": {}}
        renders = {
            "old": r_old["renders"], "r1": r_closed["renders"], "open70": r_open70["renders"],
            "hidden": r_hid["renders"], "detached": r_det["renders"], "swap": r_swap["renders"],
        }

    return {
        "components": per_comp,
        "exported_glb": str(exp_glb),
        "exported_glb_bytes": int(exp_glb.stat().st_size),
        "exported_swap_glb": str(exp_swap_glb) if exp_swap_glb.exists() else "",
        "swap_isolation_ok": swap_isolation_ok,
        "pre_swap_hashes": pre_swap_hashes,
        "refs": {"front": views[0].image_path, "back": views[1].image_path},
        "renders": renders,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _build_godot_showcase_r1(summary: dict[str, Any]) -> dict[str, Any]:
    """Create a fresh versioned interactive Godot 4.7.2 R1 showcase (preserves 5A.2 showcase!)."""
    assets_dir = SHOWCASE_R1_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    copies = {}
    mapping = [
        ("drake", summary.get("drake", {}).get("exported_glb", ""), "Drake_C2_70k_PBR_4K_r1.glb"),
        ("scout", summary.get("scout", {}).get("exported_glb", ""), "Scout_48k_PBR_2K_r1.glb"),
        ("chest", summary.get("chest", {}).get("exported_glb", ""), "Treasure_Chest_12k_PBR_2K_r1.glb"),
        ("chest_swap", summary.get("chest", {}).get("exported_swap_glb", ""), "Treasure_Chest_12k_OrigLockSwap_PBR_2K_r1.glb"),
    ]
    for key, src, dst_name in mapping:
        if src and Path(src).exists():
            dst = assets_dir / dst_name
            shutil.copy2(src, dst)
            copies[key] = str(dst)

    (SHOWCASE_R1_DIR / "project.godot").write_text(
        "[application]\n"
        'config/name="Forge3D R1 PBR Showcase"\n'
        'run/main_scene="res://showcase.tscn"\n'
        'config/features=PackedStringArray("4.7", "Forward Plus")\n'
        "[display]\n"
        "window/size/viewport_width=1440\n"
        "window/size/viewport_height=840\n",
        encoding="utf-8",
    )
    (SHOWCASE_R1_DIR / "showcase.tscn").write_text(
        """[gd_scene load_steps=11 format=3]

[ext_resource type="Script" path="res://orbit_camera.gd" id="1_cam"]
[ext_resource type="PackedScene" path="res://assets/Drake_C2_70k_PBR_4K_r1.glb" id="2_drake"]
[ext_resource type="PackedScene" path="res://assets/Scout_48k_PBR_2K_r1.glb" id="3_scout"]
[ext_resource type="PackedScene" path="res://assets/Treasure_Chest_12k_PBR_2K_r1.glb" id="4_chest"]
[ext_resource type="PackedScene" path="res://assets/Treasure_Chest_12k_OrigLockSwap_PBR_2K_r1.glb" id="5_chest_swap"]

[sub_resource type="ProceduralSkyMaterial" id="ProceduralSkyMaterial_studio"]
sky_top_color = Color(0.42, 0.44, 0.48, 1)
sky_horizon_color = Color(0.52, 0.54, 0.58, 1)
ground_bottom_color = Color(0.24, 0.26, 0.29, 1)
ground_horizon_color = Color(0.34, 0.36, 0.40, 1)
sky_energy_multiplier = 0.82
ground_energy_multiplier = 0.72

[sub_resource type="Sky" id="Sky_studio"]
sky_material = SubResource("ProceduralSkyMaterial_studio")

[sub_resource type="Environment" id="Environment_studio"]
background_mode = 1
background_color = Color(0.227, 0.243, 0.275, 1)
sky = SubResource("Sky_studio")
ambient_light_source = 3
ambient_light_sky_contribution = 1.0
ambient_light_energy = 0.48
reflected_light_source = 2
tonemap_mode = 4
tonemap_exposure = 0.76

[sub_resource type="StandardMaterial3D" id="StandardMaterial3D_floor"]
albedo_color = Color(0.18, 0.19, 0.22, 1)
roughness = 0.90
metallic = 0.0

[sub_resource type="PlaneMesh" id="PlaneMesh_floor"]
material = SubResource("StandardMaterial3D_floor")
size = Vector2(36, 36)

[node name="Forge3D_Showcase_R1" type="Node3D"]
script = ExtResource("1_cam")

[node name="WorldEnvironment" type="WorldEnvironment" parent="."]
environment = SubResource("Environment_studio")

[node name="KeyLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-34, 32, 0)
light_color = Color(1, 0.99, 0.98, 1)
light_energy = 0.92
shadow_enabled = true

[node name="FillLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-28, -45, 0)
light_color = Color(0.96, 0.98, 1, 1)
light_energy = 0.40

[node name="RimLight" type="DirectionalLight3D" parent="."]
rotation_degrees = Vector3(-26, 152, 0)
light_color = Color(0.99, 0.99, 1, 1)
light_energy = 0.34

[node name="StudioFloor" type="MeshInstance3D" parent="."]
mesh = SubResource("PlaneMesh_floor")

[node name="Drake_C2" parent="." instance=ExtResource("2_drake")]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1.0009, 0)

[node name="Scout_Human" parent="." instance=ExtResource("3_scout")]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, -2.2, 0.9981, 0)

[node name="Treasure_Chest_Modular" parent="." instance=ExtResource("4_chest")]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 2.4, 0.6558, 0)

[node name="Treasure_Chest_OrigLockSwap" parent="." instance=ExtResource("5_chest_swap")]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 5.0, 0.6558, 0)

[node name="Camera3D" type="Camera3D" parent="."]
fov = 38.0
near = 0.05
far = 120.0

[node name="HUD" type="CanvasLayer" parent="."]

[node name="ControlsLabel" type="Label" parent="HUD"]
offset_left = 18.0
offset_top = 14.0
offset_right = 980.0
offset_bottom = 68.0
theme_override_colors/font_color = Color(0.94, 0.96, 0.99, 0.95)
theme_override_colors/font_shadow_color = Color(0, 0, 0, 0.70)
theme_override_font_sizes/font_size = 15
text = "Forge3D R1 Stylized PBR Showcase (AgX + Sky IBL)  |  Drag: Orbit  •  Middle Drag: Pan  •  Scroll: Zoom
Keys: [0/R] Lineup  •  [1] Drake  •  [2] Scout  •  [3] Chest  •  [4] Swap Lock  •  [5] Drake Face  •  [6] Scout Face  •  [Space] Open/Close Lid"
""",
        encoding="utf-8",
    )
    (SHOWCASE_R1_DIR / "orbit_camera.gd").write_text(
        """extends Node3D

@onready var cam: Camera3D = $Camera3D
@onready var chest_main: Node3D = $Treasure_Chest_Modular

var yaw: float = 0.24
var pitch: float = 0.14
var distance: float = 9.0
var target: Vector3 = Vector3(1.15, 0.92, 0.0)
var goal_yaw: float = 0.24
var goal_pitch: float = 0.14
var goal_distance: float = 9.0
var goal_target: Vector3 = Vector3(1.15, 0.92, 0.0)
var lid_open: bool = false
var lid_angle: float = 0.0
var lid_hinge: Node3D = null
var _orbiting: bool = false
var _panning: bool = false

const PRESETS := {
	KEY_0: {"target": Vector3(1.15, 0.92, 0.0), "dist": 9.0, "yaw": 0.24, "pitch": 0.14},
	KEY_1: {"target": Vector3(0.0, 1.08, 0.0), "dist": 3.4, "yaw": 0.22, "pitch": 0.10},
	KEY_2: {"target": Vector3(-2.2, 1.00, 0.0), "dist": 3.1, "yaw": 0.18, "pitch": 0.08},
	KEY_3: {"target": Vector3(2.4, 0.66, 0.0), "dist": 3.1, "yaw": 0.42, "pitch": 0.26},
	KEY_4: {"target": Vector3(5.0, 0.66, 0.0), "dist": 3.1, "yaw": 0.42, "pitch": 0.26},
	KEY_5: {"target": Vector3(0.0, 1.78, 0.56), "dist": 1.15, "yaw": 0.12, "pitch": 0.05},
	KEY_6: {"target": Vector3(-2.2, 1.84, 0.08), "dist": 0.72, "yaw": 0.14, "pitch": 0.03},
}

func _ready() -> void:
	if chest_main != null:
		lid_hinge = chest_main.find_child("Socket_lid_hinge", true, false) as Node3D
	_apply_camera()

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT or mb.button_index == MOUSE_BUTTON_RIGHT:
			_orbiting = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_panning = mb.pressed
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			goal_distance = clampf(goal_distance * 0.88, 0.35, 24.0)
		elif mb.pressed and mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			goal_distance = clampf(goal_distance * 1.14, 0.35, 24.0)
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _orbiting:
			goal_yaw -= mm.relative.x * 0.0065
			goal_pitch = clampf(goal_pitch + mm.relative.y * 0.0055, -0.35, 1.35)
		elif _panning:
			var right := cam.global_transform.basis.x
			var up := cam.global_transform.basis.y
			var pan_scale := goal_distance * 0.0014
			goal_target -= right * mm.relative.x * pan_scale
			goal_target += up * mm.relative.y * pan_scale
	elif event is InputEventKey:
		var ke := event as InputEventKey
		if ke.pressed and not ke.echo:
			if PRESETS.has(ke.keycode):
				var p: Dictionary = PRESETS[ke.keycode]
				goal_target = p["target"]
				goal_distance = p["dist"]
				goal_yaw = p["yaw"]
				goal_pitch = p["pitch"]
			elif ke.keycode == KEY_SPACE:
				lid_open = not lid_open
			elif ke.keycode == KEY_R:
				var p0: Dictionary = PRESETS[KEY_0]
				goal_target = p0["target"]
				goal_distance = p0["dist"]
				goal_yaw = p0["yaw"]
				goal_pitch = p0["pitch"]

func _process(delta: float) -> void:
	var k := minf(1.0, delta * 9.0)
	yaw = lerpf(yaw, goal_yaw, k)
	pitch = lerpf(pitch, goal_pitch, k)
	distance = lerpf(distance, goal_distance, k)
	target = target.lerp(goal_target, k)
	_apply_camera()
	if lid_hinge != null:
		var goal_angle := -65.0 if lid_open else 0.0
		lid_angle = lerpf(lid_angle, goal_angle, minf(1.0, delta * 6.0))
		lid_hinge.rotation_degrees = Vector3(lid_angle, 0.0, 0.0)

func _apply_camera() -> void:
	if cam == null:
		return
	var cp := cos(pitch)
	var offset := Vector3(sin(yaw) * cp * distance, sin(pitch) * distance, cos(yaw) * cp * distance)
	cam.look_at_from_position(target + offset, target, Vector3.UP)
""",
        encoding="utf-8",
    )
    return {
        "showcase_dir": str(SHOWCASE_R1_DIR),
        "assets": copies,
        **__import__(
            "forge3d.evaluation.godot_showcase",
            fromlist=["write_windows_showcase_launcher", "import_and_verify_godot_project"],
        ).write_windows_showcase_launcher(
            SHOWCASE_R1_DIR,
            GODOT_EXE_DEFAULT,
            base_name="Launch_R1_Showcase",
            title="Forge3D R1 Stylized PBR Showcase",
        ),
        "import_verification": __import__(
            "forge3d.evaluation.godot_showcase",
            fromlist=["import_and_verify_godot_project"],
        ).import_and_verify_godot_project(
            SHOWCASE_R1_DIR,
            GODOT_EXE_DEFAULT,
            [f"assets/{Path(p).name}" for p in copies.values()],
        ),
    }


def run_evaluation(cfg: EvalConfig) -> dict[str, Any]:
    """Execute the unified Forge3D evaluation harness across requested assets and stages."""
    t_start = time.perf_counter()
    eval_dir = cfg.eval_root / cfg.tag
    sheets_dir = eval_dir / "sheets"
    godot_dir = eval_dir / "godot_shots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    pre_hashes = _snapshot_immutable_hashes()
    summary: dict[str, Any] = {
        "tag": cfg.tag,
        "baseline": cfg.baseline,
        "algo_version": ALGO_VERSION,
        "assets": cfg.assets,
        "enable_dis_flow": cfg.enable_dis_flow,
        "peak_vram_mb": _probe_vram_used_mb(),
    }

    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("Blender 5.2 not found.")
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    pipe = Phase5A2Pipeline(bridge, godot_exe=cfg.godot_exe if cfg.godot_exe.exists() else None)
    try:
        if "scout" in cfg.assets:
            print("\n=== [R1 EVAL] SCOUT HUMAN ===", flush=True)
            summary["scout"] = _ensure_scout_r1(bridge, pipe, cfg, eval_dir)
            summary["peak_vram_mb"] = max(summary["peak_vram_mb"], _probe_vram_used_mb())
        if "drake" in cfg.assets:
            print("\n=== [R1 EVAL] DRAKE CREATURE C2 ===", flush=True)
            summary["drake"] = _ensure_drake_r1(bridge, pipe, cfg, eval_dir)
            summary["peak_vram_mb"] = max(summary["peak_vram_mb"], _probe_vram_used_mb())
        if "chest" in cfg.assets:
            print("\n=== [R1 EVAL] TREASURE CHEST MODULAR ===", flush=True)
            summary["chest"] = _ensure_chest_r1(bridge, pipe, cfg, eval_dir)
            summary["peak_vram_mb"] = max(summary["peak_vram_mb"], _probe_vram_used_mb())
    finally:
        bridge.disconnect(graceful=True)

    # Godot 4.7.2 Headless Import + Real Vulkan Forward+ AgX Sky-IBL Screenshots
    godot_results: dict[str, Any] = {}
    if "godot" in cfg.stages and "godot" in cfg.engines and cfg.godot_exe.exists():
        print("\n=== [R1 EVAL] GODOT 4.7.2 AGX + SKY-IBL PARITY ===", flush=True)
        specs = [
            ("drake", [], ["Assembled_head"], [{"name": "front"}, {"name": "front_left_3q"}, {"name": "rear_left_3q"}, {"name": "gameplay_distance"}]),
            ("scout", [], ["Assembled_head"], [{"name": "front"}, {"name": "front_left_3q"}, {"name": "rear_left_3q"}, {"name": "gameplay_distance"}]),
            ("chest", ["Socket_lock", "Socket_lid_hinge"], ["Root_Treasure_Chest_45B", "Chest_Lid", "Front_Lock"], [{"name": "front"}, {"name": "front_left_3q"}, {"name": "back"}, {"name": "interior", "articulation": {"Socket_lid_hinge": {"euler_deg": [-65.0, 0.0, 0.0]}}, "dist_scale": 1.15}]),
        ]
        for key, socks, comps, gviews in specs:
            if key not in summary:
                continue
            glb = Path(summary[key]["exported_glb"])
            gv = run_godot_headless_import_smoke(glb, cfg.godot_exe, expected_sockets=socks, expected_components=comps)
            shots = render_godot_pbr_screenshots(
                glb, cfg.godot_exe, godot_dir / key,
                views=gviews, resolution=768, neutral_calibrated=True, include_calibration_swatches=True,
            )
            godot_results[key] = {"import": gv.model_dump(mode="json"), "shots": shots}
            print(f"  Godot [{key}]: import_ok={gv.godot_engine_import_ok} shots_ok={shots['ok']} errs={len(gv.godot_errors)+len(shots['errors'])}", flush=True)
    summary["godot"] = godot_results

    # Interactive Godot R1 Showcase
    if "showcase" in cfg.stages:
        summary["showcase_r1"] = _build_godot_showcase_r1(summary)

    # Quantitative Parity, Brightness, Swatch & SSIM Metrics
    metrics: dict[str, Any] = {}
    for key in ("drake", "scout", "chest"):
        if key not in summary:
            continue
        r_key = "F" if key == "scout" else "r1"
        bl_front = summary[key].get("renders", {}).get(r_key, {}).get("front", "")
        gd_front = godot_results.get(key, {}).get("shots", {}).get("screenshots", {}).get("front", "")
        m_entry: dict[str, Any] = {
            "blender_front_brightness": _measure_foreground_brightness(bl_front) if bl_front else {},
            "godot_front_brightness": _measure_foreground_brightness(gd_front) if gd_front else {},
            "blender_swatches": _measure_calibration_spheres(bl_front) if bl_front else {},
            "godot_swatches": _measure_calibration_spheres(gd_front) if gd_front else {},
            "ssim_front_vs_ref": _compute_masked_ssim(summary[key]["refs"]["front"], bl_front) if bl_front else None,
        }
        if key == "scout":
            head_f = summary["scout"]["renders"].get("F", {}).get("cu_face_front", "")
            m_entry["ssim_face_vs_ref"] = _compute_masked_ssim(summary["scout"]["refs"]["head_front"], head_f) if head_f else None
        if key == "drake":
            head_f = summary["drake"]["renders"].get("r1", {}).get("cu_face_front", "")
            m_entry["ssim_face_vs_ref"] = _compute_masked_ssim(summary["drake"]["refs"]["head_front"], head_f) if head_f else None
        if m_entry["blender_front_brightness"] and m_entry["godot_front_brightness"]:
            m_entry["bg_luma_delta"] = round(abs(m_entry["blender_front_brightness"]["bg_luma"] - m_entry["godot_front_brightness"]["bg_luma"]), 1)
            m_entry["fg_luma_delta"] = round(abs(m_entry["blender_front_brightness"].get("fg_luma_mean", 0) - m_entry["godot_front_brightness"].get("fg_luma_mean", 0)), 1)
        metrics[key] = m_entry
    summary["metrics"] = metrics

    # Build 5 Compact High-Resolution PNG Comparison Sheets
    sheets: dict[str, str] = {}
    if "sheets" in cfg.stages:
        if "scout" in summary and summary["scout"].get("renders", {}).get("F"):
            sr = summary["scout"]["renders"]
            sheets["01_lighting_ao_ablation_scout"] = str(_make_contact_sheet([
                ("Ref Head Front", summary["scout"]["refs"]["head_front"]),
                ("A. Unlit Base Color (5A.2.1)", sr["A"]["cu_face_front"]),
                ("B. Neutral Lit BC Only", sr["B"]["cu_face_front"]),
                ("C. Neutral Lit + Normal", sr["C"]["cu_face_front"]),
                ("D. Neutral Lit + AO (0.65)", sr["D"]["cu_face_front"]),
                ("E. Full Existing 5A.2.1 PBR", sr["E"]["cu_face_front"]),
                ("F. Corrected R1 PBR (Stylized)", sr["F"]["cu_face_front"]),
                ("F. R1 Unlit Base Color", sr["F_bc"]["cu_face_front"]),
            ], sheets_dir / "01_lighting_ao_ablation_scout.png", cols=4, tile_sz=480, title="R1 Sheet 01 — Controlled Lighting & AO Ablation (Scout, Identical Camera & Geometry)"))

            scout_tiles = [
                ("5A.2.1 Face (Front)", sr["E"]["cu_face_front"]),
                ("R1 Face (Front)", sr["F"]["cu_face_front"]),
                ("R1 Face (DIS Flow A/B)" if sr.get("DIS") else "R1 Face (Left)", sr["DIS"]["cu_face_front"] if sr.get("DIS") else sr["F"]["cu_face_left"]),
                ("R1 Face (Front-Left 3/4)", sr["F"]["cu_face_front_left_3q"]),
                ("R1 Face (Front-Right 3/4)", sr["F"]["cu_face_front_right_3q"]),
                ("R1 Eyes & Mouth", sr["F"]["cu_eyes_mouth_front"]),
                ("R1 Hand (Fused -> R4)", sr["F"]["cu_hand_r_front"]),
                ("R1 Neck (Front)", sr["F"]["cu_neck_front"]),
                ("R1 Full Front (Swatches)", sr["F"]["front"]),
                ("R1 Novel Rear 3/4", sr["F"]["rear_left_3q"]),
                ("R1 Novel Elevated 3/4", sr["F"]["elevated_3q"]),
                ("R1 Gameplay Distance", sr["F"]["gameplay_distance"]),
            ]
            sheets["02_scout_r1_comparison"] = str(_make_contact_sheet(
                scout_tiles, sheets_dir / "02_scout_r1_comparison_and_novel_views.png", cols=4, tile_sz=460,
                title="R1 Sheet 02 — Scout Human: Before/After, Primary-View, DIS A/B, Close-Ups & Novel Views",
            ))

        if "drake" in summary and summary["drake"].get("renders", {}).get("r1"):
            dr = summary["drake"]["renders"]
            drake_tiles = [
                ("Ref Head Front", summary["drake"]["refs"]["head_front"]),
                ("5A.2.1 Face (Front)", dr["old"]["cu_face_front"]),
                ("R1 Face (Projected Eyes)", dr["r1"]["cu_face_front"]),
                ("R1 Face (Procedural Eyes)" if dr.get("eyes_test") else "R1 Face (3/4)", dr["eyes_test"]["cu_face_front"] if dr.get("eyes_test") else dr["r1"]["cu_face_front_left_3q"]),
                ("5A.2.1 Eyes", dr["old"]["cu_eyes_front"]),
                ("R1 Eyes (Projected)", dr["r1"]["cu_eyes_front"]),
                ("R1 Eyes (Procedural)" if dr.get("eyes_test") else "R1 Auto Zones (Front)", dr["eyes_test"]["cu_eyes_front"] if dr.get("eyes_test") else dr["zones"]["front"]),
                ("R1 Armor & Buckle", dr["r1"]["cu_armor_front"]),
                ("R1 Full Front (Swatches)", dr["r1"]["front"]),
                ("R1 Novel Rear 3/4", dr["r1"]["rear_left_3q"]),
                ("R1 Novel Elevated 3/4", dr["r1"]["elevated_3q"]),
                ("R1 Gameplay Distance", dr["r1"]["gameplay_distance"]),
            ]
            sheets["03_drake_r1_comparison"] = str(_make_contact_sheet(
                drake_tiles, sheets_dir / "03_drake_r1_comparison_and_novel_views.png", cols=4, tile_sz=460,
                title="R1 Sheet 03 — Drake C2: Before/After, Stylized Auto-Zones, Eyes Test & Novel Views",
            ))

        if "chest" in summary and summary["chest"].get("renders", {}).get("r1"):
            cr = summary["chest"]["renders"]
            chest_tiles = [
                ("5A.2.1 Front", cr["old"]["front"]),
                ("R1 Front (Swatches)", cr["r1"]["front"]),
                ("5A.2.1 Back (Ghost Hole!)", cr["old"]["back"]),
                ("R1 Back (Depth-Aware Fix!)", cr["r1"]["back"]),
                ("R1 Front 3/4", cr["r1"]["front_left_3q"]),
                ("R1 Novel Rear 3/4", cr["r1"]["rear_left_3q"]),
                ("R1 Novel Elevated 3/4", cr["r1"]["elevated_3q"]),
                ("R1 Gameplay Distance", cr["r1"]["gameplay_distance"]),
                ("R1 Lock Hidden (No Ghost)", cr["hidden"]["front"]),
                ("R1 Lock Detached (3/4)", cr["detached"]["front_left_3q"]),
                ("R1 Swapped Orig Lock", cr["swap"].get("front_left_3q", "")),
                ("R1 Open 70° Interior", cr["open70"]["front_left_3q"]),
            ]
            sheets["04_chest_r1_comparison"] = str(_make_contact_sheet(
                chest_tiles, sheets_dir / "04_chest_r1_comparison_modular_and_novel_views.png", cols=4, tile_sz=450,
                title="R1 Sheet 04 — Treasure Chest: Back-Wall Fix, Stylized Matte Bands, Modular Swap & Novel Views",
            ))

        parity_tiles = []
        for key, label in (("drake", "DRAKE"), ("scout", "SCOUT"), ("chest", "CHEST")):
            if key not in summary:
                continue
            r_k = "F" if key == "scout" else "r1"
            bl_f = summary[key].get("renders", {}).get(r_k, {}).get("front", "")
            gd_s = godot_results.get(key, {}).get("shots", {}).get("screenshots", {})
            if bl_f and gd_s.get("front"):
                parity_tiles.append((f"{label} — Blender AgX + Sky IBL", bl_f))
                parity_tiles.append((f"{label} — Godot 4.7.2 AgX + Sky IBL", gd_s["front"]))
                if key == "chest" and gd_s.get("interior"):
                    parity_tiles.append((f"{label} Open -65° — Godot 4.7.2", gd_s["interior"]))
                elif gd_s.get("rear_left_3q"):
                    parity_tiles.append((f"{label} Rear 3/4 — Godot 4.7.2", gd_s["rear_left_3q"]))
                if gd_s.get("gameplay_distance"):
                    parity_tiles.append((f"{label} Gameplay — Godot 4.7.2", gd_s["gameplay_distance"]))
                elif gd_s.get("back"):
                    parity_tiles.append((f"{label} Back — Godot 4.7.2", gd_s["back"]))
        if parity_tiles:
            sheets["05_blender_godot_parity"] = str(_make_contact_sheet(
                parity_tiles, sheets_dir / "05_blender_vs_godot_parity_r1.png", cols=4, tile_sz=460,
                title="R1 Sheet 05 — Blender EEVEE vs Actual Godot 4.7.2 Vulkan Forward+ (AgX + Sky IBL + 4 Swatches)",
            ))
    summary["sheets"] = sheets

    # Verify immutable masters, previous milestone exports & settings.json untouched
    post_hashes = _snapshot_immutable_hashes()
    summary["immutable_hashes_intact"] = (pre_hashes == post_hashes)
    summary["immutable_checked_count"] = len(pre_hashes)
    summary["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    summary["peak_rss_mb"] = round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)

    metrics_path = eval_dir / f"eval_metrics_{cfg.tag}.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["metrics_json_path"] = str(metrics_path)
    print(f"\nDONE eval tag={cfg.tag} elapsed={summary['elapsed_seconds']}s immutable_intact={summary['immutable_hashes_intact']} metrics={metrics_path}", flush=True)
    return summary
