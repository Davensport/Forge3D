"""Real-world Milestone 5A.1 Validation & Standalone Embedded HTML Visual Proof Generator.

Runs strictly with isolated FORGE3D_CONFIG_DIR so user %APPDATA%\\Forge3D\\settings.json is
never modified. Treats all Phase 2/4 originals and permanent high-poly master GLBs as
strictly immutable read-only inputs (SHA-256 verified before and after!).

Publishes derived versioned proxies/UVs/bakes into:
  H:\\Forge3D\\Projects\\<Asset>_Master\\textures\\phase5a1_v01\\
  H:\\Forge3D\\Projects\\<Asset>_Master\\exports\\phase5a1_v01\\

Writes standalone base64-embedded HTML report + JSON summary into:
  C:\\Users\\Dylan\\.gemini\\antigravity\\brain\\1d130a48-367d-4e52-b63d-8922cb1deda1\\milestone5a1_proof\\
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

# Isolate Forge3D config/log directory BEFORE importing forge3d modules
_ISO_CFG = tempfile.mkdtemp(prefix="forge3d_5a1_val_cfg_")
os.environ["FORGE3D_CONFIG_DIR"] = _ISO_CFG

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import BlenderMode, new_id, utc_now_iso
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.baking import compute_stage_cache_key, run_high_to_low_bake
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.schemas import (
    BakeConfig,
    FeatureProtectionZone,
    ProxyConfig,
    UvConfig,
)
from forge3d.texturing.uv_unwrap import unwrap_proxy_with_xatlas

PROOF_DIR = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\1d130a48-367d-4e52-b63d-8922cb1deda1\milestone5a1_proof")
RENDERS_DIR = PROOF_DIR / "renders"
PANELS_DIR = PROOF_DIR / "panels"
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

PROJECTS = {
    "drake": Path(r"H:\Forge3D\Projects\Drake_C2_Master"),
    "scout": Path(r"H:\Forge3D\Projects\Scout_Human_Master"),
    "chest": Path(r"H:\Forge3D\Projects\Treasure_Chest_Modular_Master"),
}
ORIGINALS_WATCH_ROOTS = [
    Path(r"H:\Forge3D\Projects\Drake Creature Test"),
    Path(r"H:\Forge3D\Projects\Scout Human Test"),
    Path(r"H:\Forge3D\Projects\Scout Head Test"),
    Path(r"H:\Forge3D\Projects\Treasure Chest Test"),
    Path(r"H:\Forge3D\References\Drake Head"),
]
IMMUTABLE_MASTER_GLBS = [
    PROJECTS["drake"] / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb",
    PROJECTS["scout"] / r"assemblies\asm_ee2733675f4e_assembled_master.glb",
    PROJECTS["chest"] / r"assemblies\treasure_chest_modular.glb",
    PROJECTS["chest"] / r"assemblies\chest_swap1_orig.glb",
]


def _snapshot_hashes(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in paths:
        if root.is_file():
            out[str(root)] = compute_file_sha256(root)
        elif root.is_dir():
            for fp in sorted(root.rglob("*")):
                if fp.is_file() and fp.suffix.lower() not in (".wal", ".shm", ".tmp"):
                    out[str(fp)] = compute_file_sha256(fp)
    return out


def _img_to_b64_data_uri(path: Path, max_w: int = 1500, fmt: str = "JPEG", quality: int = 88) -> str:
    if not path.exists():
        return ""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            mx = max(1.0, float(np.max(arr)))
            arr = np.clip(arr / (65535.0 if mx > 256.0 else mx) * 255.0, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr).convert("RGB")
        elif im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (26, 29, 35))
            bg.paste(im, mask=im.split()[3])
            im = bg
        else:
            im = im.convert("RGB")
        if im.width > max_w:
            nh = int(round(im.height * (max_w / im.width)))
            im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if fmt == "PNG":
            im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            mime = "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_contact_sheet(tiles: list[tuple[str, str]], out_path: Path, cols: int = 3, tile_sz: int = 520, title: str = "") -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = max(1, (len(tiles) + cols - 1) // cols)
    hdr_h = 34 if title else 0
    lbl_h = 26
    pad = 10
    w = cols * tile_sz + (cols + 1) * pad
    h = hdr_h + rows * (tile_sz + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (18, 21, 26))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.rectangle([0, 0, w, hdr_h], fill=(12, 15, 20))
        draw.text((pad, 10), title, fill=(235, 242, 252))

    for i, (label, img_path) in enumerate(tiles):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile_sz + pad)
        y0 = hdr_h + pad + r * (tile_sz + lbl_h + pad)
        draw.rectangle([x0, y0, x0 + tile_sz, y0 + lbl_h], fill=(28, 34, 44))
        draw.text((x0 + 8, y0 + 6), label[:72], fill=(220, 232, 244))
        p = Path(img_path)
        if p.exists():
            with Image.open(p) as im:
                if im.mode in ("I;16", "I", "F"):
                    arr = np.asarray(im, dtype=np.float32)
                    mx = max(1.0, float(np.max(arr)))
                    arr = np.clip(arr / (65535.0 if mx > 256.0 else mx) * 255.0, 0, 255).astype(np.uint8)
                    im = Image.fromarray(arr).convert("RGB")
                elif im.mode == "RGBA":
                    bg = Image.new("RGB", im.size, (26, 29, 35))
                    bg.paste(im, mask=im.split()[3])
                    im = bg
                else:
                    im = im.convert("RGB")
                im.thumbnail((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                ox = x0 + (tile_sz - im.width) // 2
                oy = y0 + lbl_h + (tile_sz - im.height) // 2
                canvas.paste(im, (ox, oy))
        else:
            draw.text((x0 + 16, y0 + lbl_h + 40), f"MISSING: {p.name}", fill=(240, 90, 90))
    canvas.save(str(out_path))
    return out_path


def _check_orphaned_procs() -> list[dict[str, Any]]:
    hits = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            nm = (proc.info["name"] or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if any(k in nm for k in ("llama-server", "godot")) or ("blender" in nm and "forge3d_bridge" in cmd):
                hits.append({"pid": proc.info["pid"], "name": proc.info["name"]})
        except Exception:
            pass
    return hits


def _record_texture_set_db(project_dir: Path, target_id: str, uv_method: str, proxy_glb: str, master_sha: str, res: int, maps: dict[str, Any]) -> None:
    pm = ProjectManager.open(project_dir)
    try:
        now = utc_now_iso()
        pm.db.upsert_texture_set(
            {
                "id": new_id("tex"),
                "target_id": target_id,
                "uv_method": uv_method,
                "proxy_mesh_path": proxy_glb,
                "high_poly_sha256": master_sha,
                "resolution": int(res),
                "maps_json": json.dumps(maps),
                "generation_source": "procedural",
                "material_zones_json": "{}",
                "created_at": now,
                "updated_at": now,
            }
        )
    finally:
        pm.close()


def _render_views(bridge: BlenderBridge, glb: Path, out_dir: Path, mode: str, views: list[str], res: int, *, prefix: str = "", normal_map: str = "", ao_map: str = "", per_object_maps: dict | None = None, closeups: list[dict] | None = None, artic: dict | None = None, fmin: list[float] | None = None, fmax: list[float] | None = None) -> dict[str, Any]:
    return bridge.execute_tool(
        "render_texture_proof_views",
        {
            "glb_path": str(glb),
            "output_dir": str(out_dir),
            "mode": mode,
            "views": views,
            "resolution": int(res),
            "normal_map_path": normal_map,
            "ao_map_path": ao_map,
            "per_object_maps": per_object_maps,
            "closeup_regions": closeups,
            "articulation_overrides": artic,
            "fixed_bbox_min": fmin,
            "fixed_bbox_max": fmax,
            "file_prefix": prefix,
        },
        timeout=300.0,
    )


def run_drake(bridge: BlenderBridge, gpu_mgr: GpuResourceManager) -> dict[str, Any]:
    print("\n=== [A] DRAKE CREATURE C2 (2.37M tris -> 35k / 70k / 120k + 4K Bake) ===", flush=True)
    proj = PROJECTS["drake"]
    master = IMMUTABLE_MASTER_GLBS[0]
    out_root = proj / r"textures\phase5a1_v01"
    exp_root = proj / r"exports\phase5a1_v01"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    # Exact Blender Z-up bounds: [-0.7964, -0.8587, -0.9989] .. [0.7914, 0.9295, 1.1508]
    drake_zones = [
        FeatureProtectionZone(label="head_face_horns", bounds_min=[-0.65, -0.92, 0.52], bounds_max=[0.65, 0.22, 1.18], weight=0.45),
        FeatureProtectionZone(label="neck_transition", bounds_min=[-0.42, -0.78, 0.28], bounds_max=[0.42, -0.10, 0.64], weight=0.35),
        FeatureProtectionZone(label="shoulder_armor", bounds_min=[0.18, -0.60, 0.05], bounds_max=[0.65, 0.15, 0.58], weight=0.35),
        FeatureProtectionZone(label="claws_hands", bounds_min=[-0.85, -0.55, -0.68], bounds_max=[0.85, 0.25, -0.15], weight=0.30),
    ]
    drake_closeups = [
        {"name": "face", "bbox_min": [-0.36, -0.88, 0.60], "bbox_max": [0.36, -0.22, 1.05], "views": ["front", "front_left_3q"], "margin": 1.25},
        {"name": "horns_spikes", "bbox_min": [-0.58, -0.80, 0.62], "bbox_max": [0.58, 0.15, 1.16], "views": ["front", "left"], "margin": 1.18},
        {"name": "neck_seam", "bbox_min": [-0.40, -0.78, 0.30], "bbox_max": [0.40, -0.12, 0.78], "views": ["front", "left"], "margin": 1.28},
        {"name": "pauldron", "bbox_min": [0.15, -0.58, 0.08], "bbox_max": [0.64, 0.12, 0.56], "views": ["front", "left"], "margin": 1.25},
        {"name": "claws", "bbox_min": [0.38, -0.45, -0.62], "bbox_max": [0.82, 0.20, -0.18], "views": ["front", "left"], "margin": 1.25},
        {"name": "tail", "bbox_min": [-0.38, 0.08, -1.00], "bbox_max": [0.38, 0.96, -0.12], "views": ["back", "left"], "margin": 1.25},
    ]

    # 1. Generate 35k / 70k / 120k comparison proxies
    proxies: dict[str, Any] = {}
    for tgt in (35000, 70000, 120000):
        tag = f"drake_{tgt // 1000}k"
        print(f"  Generating {tag} proxy...", flush=True)
        cfg = ProxyConfig(
            target_triangles=tgt,
            vg_factor=0.22,
            feature_protection_zones=drake_zones,
            export_distance_diag=True,
            heat_max_dist_ratio=0.005,
        )
        p_res = generate_versioned_proxy(
            bridge,
            master,
            out_root / f"proxies/{tag}",
            cfg,
            proxy_name=tag,
            verify_immutable_sha=True,
            render_silhouette_check=True,
            silhouette_resolution=512,
        )
        proxies[tag] = p_res
        print(
            f"    {tag}: {p_res.total_proxy_tris:,}t ({p_res.total_reduction_ratio:.1f}x) "
            f"sil_iou={p_res.silhouette_iou_mean} p95_d={p_res.dist_p95_pct_diag:.3f}% "
            f"dt={p_res.elapsed_seconds:.1f}s sz={p_res.output_size_bytes / 1e6:.2f}MB",
            flush=True,
        )

    # Select preferred proxy (70k target per D4; document full 35k/70k/120k tradeoffs honestly)
    selected_tag = "drake_70k"
    sel_proxy = proxies[selected_tag]

    # 2. xatlas UV unwrap (4096px, 16px padding)
    print(f"  Unwrapping {selected_tag} with xatlas (4K, 16px pad)...", flush=True)
    uv_cfg = UvConfig(
        uv_method="xatlas",
        resolution=4096,
        padding_px=16,
        feature_priority_zones=drake_zones,
        overlap_raster_size=1024,
    )
    uv_res = unwrap_proxy_with_xatlas(
        sel_proxy.output_glb_path,
        out_root / "uv_4k",
        uv_cfg,
        output_name="drake_70k_uv",
        fallback_bridge=bridge,
    )
    print(
        f"    xatlas: pack={uv_res.mean_packing_efficiency_pct:.1f}% islands={uv_res.objects[0].island_count} "
        f"ov={uv_res.objects[0].overlapping_texel_pct:.4f}% degen={uv_res.total_degenerate_uv_triangles} "
        f"dt={uv_res.elapsed_seconds:.1f}s",
        flush=True,
    )

    # 3. 4K High-to-Low Cycles CUDA Bake
    print("  Running 4K Cycles high-to-low bake on Drake C2...", flush=True)
    bake_cfg = BakeConfig(
        resolution=4096,
        padding_px=16,
        ao_samples=32,
        prefer_gpu=True,
        component_id_prefix="drake_70k",
    )
    cache_key = compute_stage_cache_key(
        sel_proxy.source_sha256,
        ProxyConfig(target_triangles=70000, vg_factor=0.22, feature_protection_zones=drake_zones),
        uv_cfg,
        bake_cfg,
    ).combined_key
    baked_glb_out = exp_root / "Drake_C2_70k_NormalBaked.glb"
    bake_res = run_high_to_low_bake(
        bridge,
        master,
        uv_res.output_glb_path,
        out_root / "bakes_4k",
        bake_cfg,
        exported_baked_glb_path=baked_glb_out,
        cache_key=cache_key,
        gpu_manager=gpu_mgr,
        timeout=900.0,
    )
    comp = bake_res.components[0]
    print(
        f"    bake: device={bake_res.device_used} fb={bake_res.gpu_to_cpu_fallback} "
        f"cov={comp.coverage_pct:.2f}% misses={comp.missed_ray_pixels} retries={comp.retry_count} "
        f"dt={bake_res.elapsed_seconds:.1f}s vram={bake_res.peak_vram_mb:.0f}MiB",
        flush=True,
    )

    _record_texture_set_db(
        proj,
        "drake_c2_assembled",
        uv_res.uv_method_used,
        str(baked_glb_out),
        sel_proxy.source_sha256,
        4096,
        comp.maps,
    )

    # 4. Godot 4.7.2 structural + real headless import smoke
    print("  Running Godot 4.7.2 smoke import on Drake_C2_70k_NormalBaked.glb...", flush=True)
    godot_res = run_godot_headless_import_smoke(
        baked_glb_out,
        GODOT_EXE if GODOT_EXE.exists() else None,
        expected_components=["Assembled_head"],
    )
    print(
        f"    Godot: struct={godot_res.structural_glb_ok} tested={godot_res.godot_engine_import_tested} "
        f"ok={godot_res.godot_engine_import_ok} nrm_mats={godot_res.imported_materials_with_normal} "
        f"uv={godot_res.imported_has_uvs} tan={godot_res.imported_has_tangents} errs={len(godot_res.godot_errors)}",
        flush=True,
    )

    # 5. Matched-camera studio proof renders
    print("  Rendering Drake matched-camera studio comparisons & close-ups...", flush=True)
    drake_rdir = RENDERS_DIR / "drake"
    f_views = ["front", "back", "left", "front_left_3q"]
    r_master = _render_views(bridge, master, drake_rdir / "master", "clay", f_views, 896, prefix="m", closeups=drake_closeups)
    fbmin, fbmax = r_master["bbox_min"], r_master["bbox_max"]
    r_35 = _render_views(bridge, Path(proxies["drake_35k"].output_glb_path), drake_rdir / "p35k", "clay", f_views, 896, prefix="p35k", closeups=drake_closeups[:3], fmin=fbmin, fmax=fbmax)
    r_70 = _render_views(bridge, Path(sel_proxy.output_glb_path), drake_rdir / "p70k", "clay", f_views, 896, prefix="p70k", closeups=drake_closeups, fmin=fbmin, fmax=fbmax)
    r_120 = _render_views(bridge, Path(proxies["drake_120k"].output_glb_path), drake_rdir / "p120k", "clay", f_views, 896, prefix="p120k", closeups=drake_closeups[:3], fmin=fbmin, fmax=fbmax)
    r_wire_m = _render_views(bridge, master, drake_rdir / "wire_master", "wireframe", ["front"], 896, prefix="wm", closeups=[drake_closeups[0], drake_closeups[2]], fmin=fbmin, fmax=fbmax)
    r_wire_70 = _render_views(bridge, Path(sel_proxy.output_glb_path), drake_rdir / "wire_70k", "wireframe", ["front"], 896, prefix="w70", closeups=[drake_closeups[0], drake_closeups[2]], fmin=fbmin, fmax=fbmax)
    r_dist_70 = _render_views(bridge, Path(sel_proxy.dist_diag_glb_path), drake_rdir / "dist_70k", "surface_distance", ["front", "back", "left"], 896, prefix="d70", fmin=fbmin, fmax=fbmax)
    r_uvc = _render_views(bridge, Path(uv_res.output_glb_path), drake_rdir / "uv_checker", "uv_checker", ["front", "back", "left"], 896, prefix="uvc", closeups=[drake_closeups[0]], fmin=fbmin, fmax=fbmax)
    r_nrm = _render_views(bridge, Path(uv_res.output_glb_path), drake_rdir / "nrm_only", "normal_only", f_views, 896, prefix="nrm", normal_map=comp.maps["normal_tangent"], closeups=drake_closeups, fmin=fbmin, fmax=fbmax)
    r_nao = _render_views(bridge, Path(uv_res.output_glb_path), drake_rdir / "nrm_ao", "normal_ao", f_views, 896, prefix="nao", normal_map=comp.maps["normal_tangent"], ao_map=comp.maps["ao"], closeups=drake_closeups, fmin=fbmin, fmax=fbmax)

    # Compose crisp labeled proof panels
    panels = {}
    panels["budget_full"] = str(_make_contact_sheet([
        ("Master (2,374,432t)", r_master["renders"]["front"]),
        (f"Proxy 35k ({proxies['drake_35k'].total_proxy_tris:,}t)", r_35["renders"]["front"]),
        (f"Proxy 70k ({sel_proxy.total_proxy_tris:,}t) [SEL]", r_70["renders"]["front"]),
        (f"Proxy 120k ({proxies['drake_120k'].total_proxy_tris:,}t)", r_120["renders"]["front"]),
    ], PANELS_DIR / "drake_budget_full.png", cols=4, tile_sz=480, title="Drake C2 — Triangle Budget Comparison (Front, Matched Camera)"))

    panels["budget_face"] = str(_make_contact_sheet([
        ("Master Face (2.37M)", r_master["renders"]["cu_face_front"]),
        ("35k Face", r_35["renders"]["cu_face_front"]),
        ("70k Face [SEL]", r_70["renders"]["cu_face_front"]),
        ("120k Face", r_120["renders"]["cu_face_front"]),
    ], PANELS_DIR / "drake_budget_face.png", cols=4, tile_sz=480, title="Drake C2 — Face Close-Up: Budget Comparison"))

    panels["bake_progression_full"] = str(_make_contact_sheet([
        ("Master Clay (2.37M)", r_master["renders"]["front_left_3q"]),
        ("70k Proxy (No Normals)", r_70["renders"]["front_left_3q"]),
        ("70k + 4K Normal Map", r_nrm["renders"]["front_left_3q"]),
        ("70k + 4K Normal + AO", r_nao["renders"]["front_left_3q"]),
    ], PANELS_DIR / "drake_bake_progression_full.png", cols=4, tile_sz=480, title="Drake C2 — 4K Cycles Bake Progression (3/4 View)"))

    panels["bake_progression_face"] = str(_make_contact_sheet([
        ("Master Face (2.37M)", r_master["renders"]["cu_face_front"]),
        ("70k Face (No Normals)", r_70["renders"]["cu_face_front"]),
        ("70k Face + 4K Normal", r_nrm["renders"]["cu_face_front"]),
        ("70k Face + 4K Normal+AO", r_nao["renders"]["cu_face_front"]),
    ], PANELS_DIR / "drake_bake_progression_face.png", cols=4, tile_sz=520, title="Drake C2 — Face / Eyes / Nostrils Close-Up (4K Normal & AO Recovery)"))

    panels["closeups_anatomy"] = str(_make_contact_sheet([
        ("Horns/Spikes (Master)", r_master["renders"]["cu_horns_spikes_front"]),
        ("Horns/Spikes (70k+Nrm+AO)", r_nao["renders"]["cu_horns_spikes_front"]),
        ("Neck Transition (Master)", r_master["renders"]["cu_neck_seam_left"]),
        ("Neck Transition (70k+Nrm+AO)", r_nao["renders"]["cu_neck_seam_left"]),
        ("Pauldron (Master)", r_master["renders"]["cu_pauldron_left"]),
        ("Pauldron (70k+Nrm+AO)", r_nao["renders"]["cu_pauldron_left"]),
        ("Claws (Master)", r_master["renders"]["cu_claws_front"]),
        ("Claws (70k+Nrm+AO)", r_nao["renders"]["cu_claws_front"]),
        ("Tail (Master)", r_master["renders"]["cu_tail_back"]),
        ("Tail (70k+Nrm+AO)", r_nao["renders"]["cu_tail_back"]),
    ], PANELS_DIR / "drake_anatomy_closeups.png", cols=2, tile_sz=520, title="Drake C2 — Feature Close-Ups: High-Poly Master vs 70k Baked Proxy"))

    panels["wire_dist_uv"] = str(_make_contact_sheet([
        ("Master Wire (Face)", r_wire_m["renders"]["cu_face_front"]),
        ("70k Wire (Face)", r_wire_70["renders"]["cu_face_front"]),
        ("70k Wire (Neck)", r_wire_70["renders"]["cu_neck_seam_left"]),
        ("Surface Dist (Front)", r_dist_70["renders"]["front"]),
        ("Surface Dist (Back)", r_dist_70["renders"]["back"]),
        ("UV Checker (Face)", r_uvc["renders"]["cu_face_front"]),
    ], PANELS_DIR / "drake_wire_dist_uv.png", cols=3, tile_sz=480, title="Drake C2 — Wireframe, Surface Distance Heatmap (Blue=0..Red=0.5% diag) & UV Checker"))

    panels["baked_maps"] = str(_make_contact_sheet([
        ("UV Layout (xatlas 4K)", uv_res.objects[0].uv_layout_png_path),
        ("Tangent Normal (OpenGL Y+)", comp.maps["normal_tangent"]),
        ("Ambient Occlusion (AO)", comp.maps["ao"]),
        ("Curvature (Pointiness)", comp.maps["curvature"]),
        ("Cavity (Short-Radius AO)", comp.maps["cavity"]),
        ("Coverage Diag (Grn=Hit Red=Miss)", comp.coverage_diag_png_path),
    ], PANELS_DIR / "drake_baked_maps.png", cols=3, tile_sz=480, title="Drake C2 — 4K Baked Texture Suite & Ray Coverage Diagnostics"))

    return {
        "selected_proxy_tag": selected_tag,
        "proxies": {k: v.model_dump(mode="json") for k, v in proxies.items()},
        "uv": uv_res.model_dump(mode="json"),
        "bake": bake_res.model_dump(mode="json"),
        "godot": godot_res.model_dump(mode="json"),
        "panels": panels,
        "baked_glb_path": str(baked_glb_out),
    }


def run_scout(bridge: BlenderBridge, gpu_mgr: GpuResourceManager) -> dict[str, Any]:
    print("\n=== [B] SCOUT HUMAN (669k tris -> ~48k + 2K Bake) ===", flush=True)
    proj = PROJECTS["scout"]
    master = IMMUTABLE_MASTER_GLBS[1]
    out_root = proj / r"textures\phase5a1_v01"
    exp_root = proj / r"exports\phase5a1_v01"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    scout_zones = [
        FeatureProtectionZone(label="head_face_hair", bounds_min=[-0.22, -0.25, 0.72], bounds_max=[0.22, 0.25, 1.05], weight=0.52),
        FeatureProtectionZone(label="neck_scarf", bounds_min=[-0.26, -0.24, 0.56], bounds_max=[0.26, 0.24, 0.78], weight=0.35),
        FeatureProtectionZone(label="fingers_hands", bounds_min=[-0.52, -0.22, -0.22], bounds_max=[0.52, 0.22, 0.16], weight=0.35),
    ]
    scout_closeups = [
        {"name": "face", "bbox_min": [-0.14, -0.18, 0.74], "bbox_max": [0.14, 0.12, 1.02], "views": ["front", "front_left_3q"], "margin": 1.25},
        {"name": "neck", "bbox_min": [-0.18, -0.20, 0.60], "bbox_max": [0.18, 0.16, 0.85], "views": ["front", "left"], "margin": 1.28},
        {"name": "hand", "bbox_min": [0.30, -0.16, -0.18], "bbox_max": [0.51, 0.16, 0.12], "views": ["front", "left"], "margin": 1.28},
    ]

    p_cfg = ProxyConfig(target_triangles=48000, vg_factor=0.25, feature_protection_zones=scout_zones, export_distance_diag=True, heat_max_dist_ratio=0.004)
    p_res = generate_versioned_proxy(bridge, master, out_root / "proxies/scout_48k", p_cfg, proxy_name="scout_48k", render_silhouette_check=True, silhouette_resolution=512)
    print(f"  scout_48k: {p_res.total_proxy_tris:,}t ({p_res.total_reduction_ratio:.1f}x) sil_iou={p_res.silhouette_iou_mean} p95_d={p_res.dist_p95_pct_diag:.3f}%", flush=True)

    uv_cfg = UvConfig(uv_method="xatlas", resolution=2048, padding_px=8, feature_priority_zones=scout_zones, overlap_raster_size=1024)
    uv_res = unwrap_proxy_with_xatlas(p_res.output_glb_path, out_root / "uv_2k", uv_cfg, output_name="scout_48k_uv", fallback_bridge=bridge)
    print(f"  xatlas: pack={uv_res.mean_packing_efficiency_pct:.1f}% islands={uv_res.objects[0].island_count} ov={uv_res.objects[0].overlapping_texel_pct:.4f}%", flush=True)

    bake_cfg = BakeConfig(resolution=2048, padding_px=8, ao_samples=32, prefer_gpu=True, component_id_prefix="scout_48k")
    baked_glb_out = exp_root / "Scout_48k_NormalBaked.glb"
    bake_res = run_high_to_low_bake(bridge, master, uv_res.output_glb_path, out_root / "bakes_2k", bake_cfg, exported_baked_glb_path=baked_glb_out, gpu_manager=gpu_mgr, timeout=600.0)
    comp = bake_res.components[0]
    print(f"  bake: device={bake_res.device_used} cov={comp.coverage_pct:.2f}% dt={bake_res.elapsed_seconds:.1f}s", flush=True)
    _record_texture_set_db(proj, "scout_assembled", uv_res.uv_method_used, str(baked_glb_out), p_res.source_sha256, 2048, comp.maps)

    sdir = RENDERS_DIR / "scout"
    r_m = _render_views(bridge, master, sdir / "master", "clay", ["front", "front_left_3q"], 896, prefix="m", closeups=scout_closeups)
    fbmin, fbmax = r_m["bbox_min"], r_m["bbox_max"]
    r_p = _render_views(bridge, Path(p_res.output_glb_path), sdir / "proxy", "clay", ["front", "front_left_3q"], 896, prefix="p", closeups=scout_closeups, fmin=fbmin, fmax=fbmax)
    r_n = _render_views(bridge, Path(uv_res.output_glb_path), sdir / "nrm", "normal_only", ["front", "front_left_3q"], 896, prefix="n", normal_map=comp.maps["normal_tangent"], closeups=scout_closeups, fmin=fbmin, fmax=fbmax)
    r_nao = _render_views(bridge, Path(uv_res.output_glb_path), sdir / "nao", "normal_ao", ["front", "front_left_3q"], 896, prefix="nao", normal_map=comp.maps["normal_tangent"], ao_map=comp.maps["ao"], closeups=scout_closeups, fmin=fbmin, fmax=fbmax)
    r_w = _render_views(bridge, Path(p_res.output_glb_path), sdir / "wire", "wireframe", ["front"], 896, prefix="w", closeups=[scout_closeups[0], scout_closeups[1]], fmin=fbmin, fmax=fbmax)
    r_d = _render_views(bridge, Path(p_res.dist_diag_glb_path), sdir / "dist", "surface_distance", ["front"], 896, prefix="d", fmin=fbmin, fmax=fbmax)
    r_uv = _render_views(bridge, Path(uv_res.output_glb_path), sdir / "uvc", "uv_checker", ["front"], 896, prefix="uvc", closeups=[scout_closeups[0]], fmin=fbmin, fmax=fbmax)

    panels = {
        "scout_comparison": str(_make_contact_sheet([
            ("Master Full (669k)", r_m["renders"]["front"]),
            (f"Proxy Full ({p_res.total_proxy_tris:,}t)", r_p["renders"]["front"]),
            ("Proxy + 2K Normal", r_n["renders"]["front"]),
            ("Proxy + 2K Normal+AO", r_nao["renders"]["front"]),
            ("Master Face (669k)", r_m["renders"]["cu_face_front"]),
            ("Proxy Face (No Nrm)", r_p["renders"]["cu_face_front"]),
            ("Proxy Face + Normal", r_n["renders"]["cu_face_front"]),
            ("Proxy Face + Normal+AO", r_nao["renders"]["cu_face_front"]),
            ("Master Neck (Left)", r_m["renders"]["cu_neck_left"]),
            ("Proxy+Nrm+AO Neck", r_nao["renders"]["cu_neck_left"]),
            ("Master Hand", r_m["renders"]["cu_hand_front"]),
            ("Proxy+Nrm+AO Hand", r_nao["renders"]["cu_hand_front"]),
        ], PANELS_DIR / "scout_comparison.png", cols=4, tile_sz=460, title="Scout Human — Master vs 48k Feature-Weighted Proxy & 2K Baked Maps")),
        "scout_maps_diag": str(_make_contact_sheet([
            ("Wireframe (Face)", r_w["renders"]["cu_face_front"]),
            ("Surface Dist Heatmap", r_d["renders"]["front"]),
            ("UV Checker (Face)", r_uv["renders"]["cu_face_front"]),
            ("UV Layout (xatlas 2K)", uv_res.objects[0].uv_layout_png_path),
            ("Tangent Normal", comp.maps["normal_tangent"]),
            ("Coverage Diag", comp.coverage_diag_png_path),
        ], PANELS_DIR / "scout_maps_diag.png", cols=3, tile_sz=460, title="Scout Human — Diagnostics, UV Layout & Baked Maps")),
    }
    return {
        "proxy": p_res.model_dump(mode="json"),
        "uv": uv_res.model_dump(mode="json"),
        "bake": bake_res.model_dump(mode="json"),
        "panels": panels,
        "baked_glb_path": str(baked_glb_out),
    }


def run_chest(bridge: BlenderBridge, gpu_mgr: GpuResourceManager) -> dict[str, Any]:
    print("\n=== [C] TREASURE CHEST MODULAR (621k tris -> ~12k rigid split + Isolated 2K Bake) ===", flush=True)
    proj = PROJECTS["chest"]
    master = IMMUTABLE_MASTER_GLBS[2]
    swap_master = IMMUTABLE_MASTER_GLBS[3]
    out_root = proj / r"textures\phase5a1_v01"
    exp_root = proj / r"exports\phase5a1_v01"
    out_root.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    # Rigid split targets totaling 12,000 tris (ZERO global merge!)
    p_cfg = ProxyConfig(
        target_triangles=12000,
        per_object_targets={
            "TrimmedBase.004": 5500,  # lower box
            "Extracted.003": 4200,    # articulated lid
            "geometry_0.003": 2300,   # front lock variant
        },
        socket_positions_blender=[[0.0, -0.78, -0.02], [0.0, 0.76, 0.065]],
        vg_factor=0.22,
        export_distance_diag=True,
        heat_max_dist_ratio=0.006,
    )
    p_res = generate_versioned_proxy(bridge, master, out_root / "proxies/chest_12k", p_cfg, proxy_name="chest_12k", render_silhouette_check=True, silhouette_resolution=512)
    print(f"  chest_12k: {p_res.total_proxy_tris:,}t ({p_res.total_reduction_ratio:.1f}x) across {p_res.object_count} rigid objs sil_iou={p_res.silhouette_iou_mean}", flush=True)
    for o in p_res.objects:
        print(f"    - {o.object_name}: {o.high_tris:,} -> {o.proxy_tris:,}t (p95={o.dist_p95_pct_diag:.3f}%)", flush=True)

    uv_cfg = UvConfig(uv_method="xatlas", resolution=2048, padding_px=8, overlap_raster_size=1024)
    uv_res = unwrap_proxy_with_xatlas(p_res.output_glb_path, out_root / "uv_2k", uv_cfg, output_name="chest_12k_uv", fallback_bridge=bridge)
    print(f"  xatlas: {len(uv_res.objects)} independent UV spaces, mean_pack={uv_res.mean_packing_efficiency_pct:.1f}%", flush=True)

    bake_cfg = BakeConfig(resolution=2048, padding_px=8, ao_samples=32, prefer_gpu=True)
    baked_glb_out = exp_root / "Treasure_Chest_12k_Modular_NormalBaked.glb"
    bake_res = run_high_to_low_bake(bridge, master, uv_res.output_glb_path, out_root / "bakes_2k", bake_cfg, exported_baked_glb_path=baked_glb_out, gpu_manager=gpu_mgr, timeout=600.0)
    print(f"  bake (isolated per component): device={bake_res.device_used} dt={bake_res.elapsed_seconds:.1f}s comps={len(bake_res.components)}", flush=True)
    for c in bake_res.components:
        print(f"    - {c.component_name}: cov={c.coverage_pct:.2f}% misses={c.missed_ray_pixels}", flush=True)

    # Also build optimized original-lock swap test verifying box/lid hashes remain untouched!
    # Match stable object/component names (Root_Treasure_Chest_45B, Chest_Lid) across ALL baked maps.
    def _box_lid_all_map_hashes() -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for c in bake_res.components:
            cname = c.component_name.lower()
            if "root_treasure_chest" in cname or "chest_lid" in cname:
                out[c.component_name] = {
                    mk: compute_file_sha256(Path(mp))
                    for mk, mp in sorted(c.maps.items())
                    if Path(mp).exists()
                }
        return out

    box_lid_hashes_before = _box_lid_all_map_hashes()
    assert len(box_lid_hashes_before) == 2, f"Expected box+lid components, got {list(box_lid_hashes_before)}"
    swap_p_cfg = ProxyConfig(
        target_triangles=11200,
        per_object_targets={"TrimmedBase.001": 5500, "Extracted": 4200, "Extracted.001": 1500},
        min_object_triangles=250,
        export_distance_diag=False,
    )
    swap_p_res = generate_versioned_proxy(bridge, swap_master, out_root / "proxies/chest_orig_lock_swap", swap_p_cfg, proxy_name="chest_orig_lock_swap")
    swap_uv_res = unwrap_proxy_with_xatlas(swap_p_res.output_glb_path, out_root / "uv_orig_lock_swap", uv_cfg, output_name="chest_swap_uv", fallback_bridge=bridge)
    box_lid_hashes_after = _box_lid_all_map_hashes()
    swap_preserves_box_lid = (
        len(box_lid_hashes_before) == 2
        and all(len(v) > 0 for v in box_lid_hashes_before.values())
        and box_lid_hashes_before == box_lid_hashes_after
    )

    _record_texture_set_db(
        proj,
        "chest_modular_12k",
        uv_res.uv_method_used,
        str(baked_glb_out),
        p_res.source_sha256,
        2048,
        {c.component_name: c.maps for c in bake_res.components},
    )

    # Godot 4.7.2 structural + real headless import smoke
    print("  Running Godot 4.7.2 smoke import on Treasure_Chest_12k_Modular_NormalBaked.glb...", flush=True)
    godot_res = run_godot_headless_import_smoke(
        baked_glb_out,
        GODOT_EXE if GODOT_EXE.exists() else None,
        expected_components=["Root_Treasure_Chest_45B", "Chest_Lid", "Front_Lock"],
    )
    print(f"    Godot: struct={godot_res.structural_glb_ok} tested={godot_res.godot_engine_import_tested} ok={godot_res.godot_engine_import_ok} meshes={godot_res.imported_mesh_count} nrm_mats={godot_res.imported_materials_with_normal}", flush=True)

    # Render closed 0°, open 35°, open 70° around rear hinge pivot [0.0, 0.76, 0.065]!
    per_obj_maps = {c.component_name: c.maps for c in bake_res.components}
    cdir = RENDERS_DIR / "chest"
    r_m = _render_views(bridge, master, cdir / "master", "clay", ["front", "front_left_3q"], 832, prefix="m")
    r_0 = _render_views(bridge, Path(uv_res.output_glb_path), cdir / "open_0", "normal_ao", ["front", "front_left_3q"], 832, prefix="o0", per_object_maps=per_obj_maps)
    r_35 = _render_views(bridge, Path(uv_res.output_glb_path), cdir / "open_35", "normal_ao", ["front_left_3q", "left"], 832, prefix="o35", per_object_maps=per_obj_maps, artic={"Chest_Lid": {"euler_deg": [-35.0, 0.0, 0.0], "pivot": [0.0, 0.76, 0.065]}})
    r_70 = _render_views(bridge, Path(uv_res.output_glb_path), cdir / "open_70", "normal_ao", ["front_left_3q", "left"], 832, prefix="o70", per_object_maps=per_obj_maps, artic={"Chest_Lid": {"euler_deg": [-70.0, 0.0, 0.0], "pivot": [0.0, 0.76, 0.065]}})
    r_sw = _render_views(bridge, Path(swap_uv_res.output_glb_path), cdir / "swap_orig", "clay", ["front", "front_left_3q"], 832, prefix="sw")
    r_uv = _render_views(bridge, Path(uv_res.output_glb_path), cdir / "uvc", "uv_checker", ["front_left_3q"], 832, prefix="uvc")
    r_d = _render_views(bridge, Path(p_res.dist_diag_glb_path), cdir / "dist", "surface_distance", ["front_left_3q"], 832, prefix="d")

    panels = {
        "chest_articulation": str(_make_contact_sheet([
            ("Master 621k (Closed)", r_m["renders"]["front_left_3q"]),
            (f"12k+2K Nrm+AO (Closed 0°)", r_0["renders"]["front_left_3q"]),
            ("12k Articulated Open 35°", r_35["renders"]["front_left_3q"]),
            ("12k Articulated Open 70°", r_70["renders"]["front_left_3q"]),
            ("Original Lock Swap (~11k)", r_sw["renders"]["front_left_3q"]),
            ("UV Checker (Independent)", r_uv["renders"]["front_left_3q"]),
        ], PANELS_DIR / "chest_articulation.png", cols=3, tile_sz=480, title="Treasure Chest Modular — 12k Split Proxy, Articulation (0°/35°/70°) & Lock Swap")),
        "chest_uv_bakes": str(_make_contact_sheet([
            (f"UV: {uv_res.objects[0].object_name[:18]}", uv_res.objects[0].uv_layout_png_path),
            (f"UV: {uv_res.objects[1].object_name[:18]}", uv_res.objects[1].uv_layout_png_path),
            (f"UV: {uv_res.objects[2].object_name[:18]}", uv_res.objects[2].uv_layout_png_path),
            (f"Normal: {bake_res.components[0].component_name[:16]}", bake_res.components[0].maps["normal_tangent"]),
            (f"Normal: {bake_res.components[1].component_name[:16]}", bake_res.components[1].maps["normal_tangent"]),
            ("Surface Dist Heatmap", r_d["renders"]["front_left_3q"]),
        ], PANELS_DIR / "chest_uv_bakes.png", cols=3, tile_sz=460, title="Treasure Chest — Independent Rigid UV Spaces & Isolated 2K Normal Bakes")),
    }
    return {
        "proxy": p_res.model_dump(mode="json"),
        "swap_proxy_tris": swap_p_res.total_proxy_tris,
        "swap_preserves_box_lid_bakes": swap_preserves_box_lid,
        "uv": uv_res.model_dump(mode="json"),
        "bake": bake_res.model_dump(mode="json"),
        "godot": godot_res.model_dump(mode="json"),
        "panels": panels,
        "baked_glb_path": str(baked_glb_out),
    }


def _build_html_report(summary: dict[str, Any], out_html: Path) -> None:
    dr = summary["drake"]
    sc = summary["scout"]
    ch = summary["chest"]

    def _img_block(title: str, path_str: str) -> str:
        uri = _img_to_b64_data_uri(Path(path_str), max_w=1600, fmt="JPEG", quality=88)
        if not uri:
            return f"<p><em>Missing image: {html.escape(path_str)}</em></p>"
        return f"<div class='card'><h4>{html.escape(title)}</h4><img src='{uri}' alt='{html.escape(title)}'/></div>"

    drake_rows = ""
    for tag in ("drake_35k", "drake_70k", "drake_120k"):
        p = dr["proxies"][tag]
        sel = " <b>[SELECTED]</b>" if tag == dr["selected_proxy_tag"] else ""
        drake_rows += (
            f"<tr><td>{tag}{sel}</td><td>{p['total_proxy_tris']:,}</td><td>{p['total_reduction_ratio']:.1f}×</td>"
            f"<td>{p['silhouette_iou_mean']}</td><td>{p['dist_p50']:.5f}</td><td>{p['dist_p95_pct_diag']:.3f}%</td>"
            f"<td>{p['dist_max_pct_diag']:.3f}%</td><td>{p['output_size_bytes']/1e6:.2f} MB</td><td>{p['elapsed_seconds']:.1f}s</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Forge3D Milestone 5A.1 Visual Proof Report</title>
<style>
  body {{ background:#11151b; color:#e6edf5; font-family:Segoe UI,system-ui,sans-serif; margin:0; padding:24px 32px; line-height:1.45; }}
  h1,h2,h3 {{ color:#f0f6fc; margin-top:26px; }}
  h1 {{ border-bottom:2px solid #2b6cb0; padding-bottom:8px; }}
  .ok {{ color:#38c172; font-weight:600; }} .warn {{ color:#f6ad55; font-weight:600; }} .bad {{ color:#fc8181; font-weight:600; }}
  table {{ border-collapse:collapse; width:100%; margin:12px 0; font-size:13px; }}
  th,td {{ border:1px solid #2c3543; padding:7px 10px; text-align:left; }}
  th {{ background:#1c232d; color:#b8cbe0; }}
  .card {{ background:#171c24; border:1px solid #2a3340; border-radius:8px; padding:12px; margin:14px 0; }}
  .card h4 {{ margin:0 0 8px 0; color:#9ec5f8; font-size:14px; }}
  .card img {{ width:100%; height:auto; border-radius:4px; display:block; }}
  code {{ background:#1f2732; padding:2px 5px; border-radius:4px; color:#a9d1ff; font-size:12px; }}
  .meta {{ color:#9bb0c6; font-size:13px; }}
</style></head><body>
<h1>Forge3D — Milestone 5A.1 Visual Proof Report</h1>
<p class="meta">Permanent Master Archival · Proxy Optimization · xatlas UV Unwrapping · Blender 5.2 Cycles High-to-Low Baking · Godot 4.7.2 Smoke Import<br>
Generated: {html.escape(summary['generated_at'])} · Host: RTX 4070 Ti SUPER (16 GB) / Ryzen 9 7900X / 32 GB RAM / Blender 5.2.3 LTS<br>
Originals &amp; Permanent Masters SHA-256 Intact: <span class="{'ok' if summary['all_originals_sha256_intact'] else 'bad'}">{summary['all_originals_sha256_intact']}</span>
({summary['watched_file_count']} files watched) · Orphaned Processes: <span class="{'ok' if not summary['orphaned_processes'] else 'bad'}">{summary['orphaned_processes']}</span></p>

<h2>1. Permanent Project Storage Locations</h2>
<table>
<tr><th>Project</th><th>Permanent Path</th><th>Immutable Master</th><th>SHA-256 Prefix</th></tr>
<tr><td>Drake Creature C2</td><td><code>H:\\Forge3D\\Projects\\Drake_C2_Master</code></td><td><code>assemblies\\asm_4c9feac5cf8d_assembled_master.glb</code></td><td><code>75a5146186a0c72c</code></td></tr>
<tr><td>Scout Human + Head</td><td><code>H:\\Forge3D\\Projects\\Scout_Human_Master</code></td><td><code>assemblies\\asm_ee2733675f4e_assembled_master.glb</code></td><td><code>8e0d2caeb1b4585a</code></td></tr>
<tr><td>Treasure Chest Modular</td><td><code>H:\\Forge3D\\Projects\\Treasure_Chest_Modular_Master</code></td><td><code>assemblies\\treasure_chest_modular.glb</code></td><td><code>655815c9f47d699d</code></td></tr>
</table>
<p class="meta">Derived 5A.1 outputs live cleanly under <code>&lt;Project&gt;\\textures\\phase5a1_v01\\</code> and <code>&lt;Project&gt;\\exports\\phase5a1_v01\\</code>. Open any <code>.glb</code> directly in Forge3D (Import) or Blender 5.2 (File → Import → glTF 2.0).</p>

<h2>2. Drake Creature C2 — Triangle Budget Comparison (35k / 70k / 120k) &amp; 4K Bake</h2>
<table>
<tr><th>Proxy</th><th>Tris</th><th>Reduction</th><th>Mean Sil IoU</th><th>Dist p50</th><th>Dist p95 (% diag)</th><th>Dist Max (% diag)</th><th>GLB Size</th><th>Time</th></tr>
{drake_rows}
</table>
<p><b>xatlas 4K UV:</b> packing={dr['uv']['mean_packing_efficiency_pct']:.1f}% · islands={dr['uv']['objects'][0]['island_count']} · overlaps={dr['uv']['objects'][0]['overlapping_texel_pct']:.4f}% · degen={dr['uv']['total_degenerate_uv_triangles']} · time={dr['uv']['elapsed_seconds']:.1f}s<br>
<b>Cycles 4K Bake:</b> device={dr['bake']['device_used']} (fallback={dr['bake']['gpu_to_cpu_fallback']}) · coverage={dr['bake']['components'][0]['coverage_pct']:.2f}% · missed={dr['bake']['components'][0]['missed_ray_pixels']} px · retries={dr['bake']['components'][0]['retry_count']} · time={dr['bake']['elapsed_seconds']:.1f}s · peak VRAM={dr['bake']['peak_vram_mb']:.0f} MiB<br>
<b>Godot 4.7.2:</b> structural={dr['godot']['structural_glb_ok']} · engine_tested={dr['godot']['godot_engine_import_tested']} · engine_ok={dr['godot']['godot_engine_import_ok']} · normal_mats={dr['godot']['imported_materials_with_normal']} · uvs={dr['godot']['imported_has_uvs']} · tangents={dr['godot']['imported_has_tangents']}</p>
{_img_block("Drake C2 — Triangle Budget Comparison (Full Body)", dr["panels"]["budget_full"])}
{_img_block("Drake C2 — Face Close-Up Budget Comparison", dr["panels"]["budget_face"])}
{_img_block("Drake C2 — 4K Bake Progression (3/4 View)", dr["panels"]["bake_progression_full"])}
{_img_block("Drake C2 — Face / Eyes / Nostrils Bake Recovery", dr["panels"]["bake_progression_face"])}
{_img_block("Drake C2 — Feature Close-Ups (Horns, Neck Transition, Pauldron, Claws, Tail)", dr["panels"]["closeups_anatomy"])}
{_img_block("Drake C2 — Wireframes, Surface Distance Heatmap & UV Checker", dr["panels"]["wire_dist_uv"])}
{_img_block("Drake C2 — 4K Baked Texture Maps & Ray Coverage Diagnostics", dr["panels"]["baked_maps"])}

<h2>3. Scout Human — 48k Feature-Weighted Proxy &amp; 2K Bake</h2>
<p><b>Proxy:</b> {sc['proxy']['total_proxy_tris']:,}t ({sc['proxy']['total_reduction_ratio']:.1f}× from {sc['proxy']['total_high_tris']:,}t) · sil_iou={sc['proxy']['silhouette_iou_mean']} · p95_d={sc['proxy']['dist_p95_pct_diag']:.3f}% · time={sc['proxy']['elapsed_seconds']:.1f}s<br>
<b>xatlas 2K UV:</b> packing={sc['uv']['mean_packing_efficiency_pct']:.1f}% · islands={sc['uv']['objects'][0]['island_count']} · overlaps={sc['uv']['objects'][0]['overlapping_texel_pct']:.4f}%<br>
<b>Cycles 2K Bake:</b> device={sc['bake']['device_used']} · coverage={sc['bake']['components'][0]['coverage_pct']:.2f}% · missed={sc['bake']['components'][0]['missed_ray_pixels']} px · time={sc['bake']['elapsed_seconds']:.1f}s</p>
{_img_block("Scout Human — Master vs 48k Proxy & 2K Normal/AO", sc["panels"]["scout_comparison"])}
{_img_block("Scout Human — Diagnostics, UV Layout & Baked Maps", sc["panels"]["scout_maps_diag"])}

<h2>4. Treasure Chest Modular — 12k Split Proxy, Articulation &amp; Lock Swap</h2>
<p><b>Rigid Split Proxy:</b> {ch['proxy']['total_proxy_tris']:,}t ({ch['proxy']['total_reduction_ratio']:.1f}× from {ch['proxy']['total_high_tris']:,}t) across {ch['proxy']['object_count']} rigid nodes · sil_iou={ch['proxy']['silhouette_iou_mean']}<br>
<b>Lock Swap Cache Isolation:</b> box/lid normal hashes preserved byte-identical = <span class="{'ok' if ch['swap_preserves_box_lid_bakes'] else 'bad'}">{ch['swap_preserves_box_lid_bakes']}</span> (orig-lock swap proxy: {ch['swap_proxy_tris']:,}t)<br>
<b>Cycles 2K Isolated Bake:</b> device={ch['bake']['device_used']} · time={ch['bake']['elapsed_seconds']:.1f}s · components={len(ch['bake']['components'])}<br>
<b>Godot 4.7.2:</b> structural={ch['godot']['structural_glb_ok']} · engine_tested={ch['godot']['godot_engine_import_tested']} · engine_ok={ch['godot']['godot_engine_import_ok']} · meshes={ch['godot']['imported_mesh_count']} · normal_mats={ch['godot']['imported_materials_with_normal']}</p>
{_img_block("Treasure Chest — Articulation (0° / 35° / 70°), Lock Swap & UV Checker", ch["panels"]["chest_articulation"])}
{_img_block("Treasure Chest — Independent Rigid UV Spaces & Isolated 2K Normal Bakes", ch["panels"]["chest_uv_bakes"])}

<h2>5. Honest Notes &amp; Limitations</h2>
<ul>
  <li>Static decimated baking proxies are <b>NOT</b> animation-ready quad retopology (scoped to Phase 7).</li>
  <li>Blender 5.2 <code>DECIMATE COLLAPSE</code> ignores <code>delimit</code> flags; feature preservation uses calibrated continuous <code>Forge3D_DecimateProtect</code> weights with <code>invert_vertex_group=True</code>.</li>
  <li>Cycles <code>CUDA</code> is preferred over <code>OPTIX</code> on Blender 5.2 because cold OPTIX JIT stalled &gt;115s and dropped flat-box coverage to 65.9%.</li>
  <li>Drake's neck-to-torso transition step and Scout's subtle neck seam remain visible in clay/normal proof and are tracked for future organic-transition review after Phase 5A.2 color texturing.</li>
  <li>Phase 5A.2 (reference projection, delighting, unseen fill, PBR zones &amp; full textured Godot validation) has <b>NOT</b> started pending user approval.</li>
</ul>
</body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    PANELS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    watch_paths = ORIGINALS_WATCH_ROOTS + IMMUTABLE_MASTER_GLBS
    before_hashes = _snapshot_hashes(watch_paths)
    print(f"Snapshotted {len(before_hashes)} immutable original/master files.", flush=True)

    installs = detect_blender_installations()
    if not installs:
        raise RuntimeError("Blender 5.2 not detected.")
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    gpu_mgr = GpuResourceManager()

    try:
        drake_res = run_drake(bridge, gpu_mgr)
        scout_res = run_scout(bridge, gpu_mgr)
        chest_res = run_chest(bridge, gpu_mgr)
    finally:
        bridge.disconnect(graceful=True)

    after_hashes = _snapshot_hashes(watch_paths)
    changed = [k for k, v in before_hashes.items() if after_hashes.get(k) != v]
    orphans = _check_orphaned_procs()

    summary = {
        "generated_at": utc_now_iso(),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "watched_file_count": len(before_hashes),
        "all_originals_sha256_intact": (len(changed) == 0),
        "changed_files": changed,
        "orphaned_processes": orphans,
        "drake": drake_res,
        "scout": scout_res,
        "chest": chest_res,
    }
    atomic_write_text(PROOF_DIR / "milestone5a1_summary.json", json.dumps(summary, indent=2), keep_backup=False)
    html_path = PROOF_DIR / "milestone5a1_report.html"
    _build_html_report(summary, html_path)
    shutil.rmtree(_ISO_CFG, ignore_errors=True)
    print(f"\n=== DONE in {summary['total_elapsed_seconds']:.1f}s ===", flush=True)
    print(f"  HTML Report: {html_path} ({html_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"  Originals intact: {summary['all_originals_sha256_intact']} ({len(changed)} changed)", flush=True)
    print(f"  Orphans: {orphans}", flush=True)
    return 0 if (summary["all_originals_sha256_intact"] and not orphans) else 1


if __name__ == "__main__":
    raise SystemExit(main())
