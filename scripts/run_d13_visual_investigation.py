"""D13 Visual Quality Investigation — Controlled Variants A, B, C, D, E & Phase 2 Provenance Audit.

Saves ALL artifacts strictly under H:\\Forge3D\\Evaluation\\d13_visual_investigation\\:
  - Variant A: Max-quality raw Hunyuan3D-2mv (75 steps, octree=640, cfg=5.0, seed=42) + 30K/70K/150K proxies
  - Variant B: Max-quality AI textured @ 2048px (MV-Adapter 30 steps/768px native, NO Marigold) on 30K/70K/150K
  - Variant C: Same AI textured WITH Marigold-IID Lighting & Appearance on 70K & 150K
  - Variant D: Max-quality procedural component-first (`procedural_precision`) on B-70K
  - Variant E: NEW Fidelity-First Hybrid (`fidelity_first_hybrid`) on B-70K, B-150K, C-70K
  - Phase 2 Audit: `provenance_audit.json` (UV stretch, normal energy, base color sat/ΔE, ORM stats, retention %)

Zero original benchmark files (`Test_U02`, `d13_production`) are ever modified!
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import trimesh
from PIL import Image

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
os.environ["FORGE3D_CONFIG_DIR"] = tempfile.mkdtemp(prefix="forge3d_vis_inv_")

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_visual_investigation")
NEUTRAL_REFS = Path(r"H:\Forge3D\Evaluation\d13_production\neutral_test_u02_refs")
ORIG_D12_GLB = Path(r"H:\Forge3D\Projects\Test_U02\exports\Test_U02_wf_20261227_235627.glb")
CUR_D13_GLB = next(
    (p for p in Path(r"H:\Forge3D\Evaluation\d13_production\test_b_fresh\project_parent").rglob("exports/NeutralAsset_B01_wf_*.glb") if "source_highres" not in p.name),
    Path(""),
)
MODELS_DIR = Path(r"H:\Forge3D\Models")
AI_PY = ROOT / ".venv-ai" / "Scripts" / "python.exe"
TEX_PY = ROOT / ".venv-tex" / "Scripts" / "python.exe"
LLAMA_EXE = Path(r"D:\llama.cpp\llama-server.exe")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

SEED = 42
MAX_STEPS = 75
MAX_OCTREE = 640
CFG_SCALE = 5.0
MV_STEPS = 30
MV_RES = 768
OUT_TEX_RES = 2048


def _audit_glb_visual_metrics(glb_path: Path, ref_front_path: Path | None = None) -> dict[str, Any]:
    """Measure triangle count, UV stretch, normal detail energy, base color sat/contrast, ORM & ΔE."""
    from forge3d.components.fidelity_texturing import audit_glb_textures, extract_glb_embedded_textures
    from forge3d.generation.candidate_evaluator import _compute_mesh_health_and_detail

    if not glb_path.exists():
        return {"exists": False}

    t_audit = audit_glb_textures(glb_path)
    texs = extract_glb_embedded_textures(glb_path)
    hd = _compute_mesh_health_and_detail(glb_path)

    # UV stretch (ratio of normalized UV area to normalized 3D area per triangle)
    uv_stretch_p95 = None
    uv_stretch_med = None
    uv_coverage_est = None
    try:
        sc = trimesh.load(str(glb_path), force="scene", process=False)
        geoms = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
        ratios = []
        uv_areas_sum = 0.0
        for g in geoms:
            if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
                continue
            uv = getattr(getattr(g, "visual", None), "uv", None)
            if uv is None or len(uv) != len(g.vertices):
                continue
            uv = np.asarray(uv, dtype=np.float64)
            f = np.asarray(g.faces, dtype=np.int64)
            a3 = np.asarray(g.area_faces, dtype=np.float64)
            u0, u1, u2 = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]
            a2 = 0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1]))
            valid = (a3 > 1e-9) & (a2 > 1e-10)
            if np.any(valid):
                s3 = float(np.sum(a3[valid]))
                s2 = float(np.sum(a2[valid]))
                uv_areas_sum += s2
                r = (a2[valid] / max(s2, 1e-12)) / (a3[valid] / max(s3, 1e-12))
                # Fold ratio >= 1.0 to measure isotropic distortion
                sym_r = np.maximum(r, 1.0 / np.maximum(r, 1e-6))
                ratios.append(sym_r)
        if ratios:
            all_r = np.concatenate(ratios)
            uv_stretch_med = round(float(np.median(all_r)), 3)
            uv_stretch_p95 = round(float(np.percentile(all_r, 95)), 3)
            uv_coverage_est = round(min(1.0, uv_areas_sum), 4)
    except Exception:
        pass

    bc = texs.get("base_color")
    bc_stats: dict[str, Any] = {}
    if bc is not None:
        mask = np.max(bc, axis=2) > 10
        if np.any(mask):
            hsv = cv2.cvtColor(bc, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(bc, cv2.COLOR_RGB2GRAY).astype(np.float32)
            lap = cv2.Laplacian(gray, cv2.CV_32F)
            bc_stats = {
                "resolution": f"{bc.shape[1]}x{bc.shape[0]}",
                "mean_saturation": round(float(np.mean(hsv[:, :, 1][mask]) / 255.0), 4),
                "luma_std": round(float(np.std(gray[mask]) / 255.0), 4),
                "albedo_detail_lap_var": round(float(np.var(lap[mask])), 2),
                "mean_rgb": [round(float(x) / 255.0, 3) for x in np.mean(bc[mask], axis=0)],
            }
            if ref_front_path and ref_front_path.exists():
                from forge3d.texturing.projection import extract_reference_foreground

                r_u8, r_fg, _ = extract_reference_foreground(ref_front_path, erode_px=2, exclude_interior_bg_holes=True)
                if np.any(r_fg):
                    lab_b = cv2.cvtColor(bc[mask].reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)
                    lab_r = cv2.cvtColor(r_u8[r_fg].reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)
                    bc_stats["global_palette_delta_e_vs_front_ref"] = round(
                        float(np.linalg.norm(np.mean(lab_b, axis=(0, 1)) - np.mean(lab_r, axis=(0, 1)))), 2
                    )

    nrm = texs.get("normal_tangent")
    nrm_stats: dict[str, Any] = {}
    if nrm is not None:
        # Tangent normal XY deviation energy measures real sculpted detail transfer!
        nf = nrm.astype(np.float32) / 255.0 * 2.0 - 1.0
        xy_mag = np.hypot(nf[:, :, 0], nf[:, :, 1])
        mask_n = np.max(nrm, axis=2) > 10
        if np.any(mask_n):
            gx = cv2.Sobel(xy_mag, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(xy_mag, cv2.CV_32F, 0, 1, ksize=3)
            nrm_stats = {
                "resolution": f"{nrm.shape[1]}x{nrm.shape[0]}",
                "xy_deviation_mean": round(float(np.mean(xy_mag[mask_n])), 4),
                "xy_deviation_p95": round(float(np.percentile(xy_mag[mask_n], 95)), 4),
                "normal_gradient_energy": round(float(np.mean(np.hypot(gx[mask_n], gy[mask_n]))), 4),
            }

    orm = texs.get("orm")
    orm_stats: dict[str, Any] = {}
    if orm is not None:
        mask_o = np.max(orm, axis=2) > 5
        if np.any(mask_o):
            ao = orm[:, :, 0][mask_o].astype(np.float32) / 255.0
            rg = orm[:, :, 1][mask_o].astype(np.float32) / 255.0
            mt = orm[:, :, 2][mask_o].astype(np.float32) / 255.0
            orm_stats = {
                "ao_mean": round(float(np.mean(ao)), 4),
                "roughness_mean": round(float(np.mean(rg)), 4),
                "roughness_std": round(float(np.std(rg)), 4),
                "metallic_mean": round(float(np.mean(mt)), 4),
                "metallic_gt_05_pct": round(float(np.mean(mt > 0.5) * 100.0), 2),
            }

    return {
        "exists": True,
        "glb_path": str(glb_path),
        "size_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "triangles": int(hd.get("triangle_count", 0)),
        "vertices": int(hd.get("vertex_count", 0)),
        "geom_non_manifold_edges": int(hd.get("geom_non_manifold_edges", 0)),
        "raw_non_manifold_edges": int(hd.get("non_manifold_edges", 0)),
        "degenerate_faces": int(hd.get("degenerate_faces", 0)),
        "laplacian_detail_edge_normalized": float(hd.get("laplacian_detail_edge_normalized", 0.0)),
        "materials": int(t_audit.get("materials", 0)),
        "embedded_images": int(t_audit.get("images", 0)),
        "max_tex_res": int(t_audit.get("max_res", 0)),
        "has_uv0": bool(t_audit.get("has_uv0", False)),
        "uv_stretch_median": uv_stretch_med,
        "uv_stretch_p95": uv_stretch_p95,
        "uv_area_coverage_est": uv_coverage_est,
        "base_color_stats": bc_stats,
        "normal_stats": nrm_stats,
        "orm_stats": orm_stats,
    }


def _save_manifest(data: dict[str, Any]) -> None:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    (EVAL_ROOT / "investigation_manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> int:
    t_all = time.perf_counter()
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    for sub in ("variant_a", "variant_b", "variant_c", "variant_d", "variant_e", "project_parent"):
        (EVAL_ROOT / sub).mkdir(parents=True, exist_ok=True)

    from forge3d.blender.bridge import BlenderBridge
    from forge3d.blender.detector import detect_blender_installations
    from forge3d.components.component_first_runner import run_autonomous_component_first
    from forge3d.core.models import AssetCategory, BlenderMode, ReferenceSlotType
    from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
    from forge3d.generation.preprocessor import _prepare_one_image
    from forge3d.generation.schemas import (
        BackgroundIsolationMode,
        GenerationParams,
        PreparedReferenceBundle,
        PreparedViewImage,
    )
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.models.catalog import get_model_entry
    from forge3d.project.manager import ProjectManager
    from forge3d.references.processor import import_reference_file
    from forge3d.texturing.desktop_texturing import run_desktop_texturing_stage
    from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke

    manifest: dict[str, Any] = {
        "settings": {
            "seed": SEED, "max_steps": MAX_STEPS, "max_octree": MAX_OCTREE,
            "cfg_scale": CFG_SCALE, "mvadapter_steps": MV_STEPS,
            "mvadapter_native_resolution": MV_RES, "output_texture_resolution": OUT_TEX_RES,
        },
        "timings": {},
        "artifacts": {},
        "provenance_by_variant": {},
        "texturing_reports": {},
        "godot_checks": {},
    }

    # Create a dedicated clean neutral project holding the 4 neutral references for texturing
    proj_parent = EVAL_ROOT / "project_parent"
    proj_dir = proj_parent / "VisualInv_Neutral"
    if (proj_dir / "project.json").exists():
        pm = ProjectManager.open(proj_dir)
    else:
        pm = ProjectManager.create(proj_parent, name="VisualInv_Neutral", asset_category=AssetCategory.PROP)
        for slot, fn in [
            (ReferenceSlotType.FRONT, "view_front.png"),
            (ReferenceSlotType.BACK, "view_back.png"),
            (ReferenceSlotType.LEFT, "view_left.png"),
            (ReferenceSlotType.RIGHT, "view_right.png"),
        ]:
            pm.metadata.references.append(import_reference_file(pm, slot, NEUTRAL_REFS / fn))
        pm.save()
    refs = {
        slot: NEUTRAL_REFS / f"view_{slot}.png"
        for slot in ("front", "back", "left", "right")
    }

    # ------------------------------------------------------------------
    # VARIANT A — Maximum-Quality Raw Hunyuan3D Geometry (75 steps, 640^3)
    # ------------------------------------------------------------------
    va_raw = EVAL_ROOT / "variant_a" / "variant_a_raw_steps75_oct640_s42.glb"
    va_meta_p = EVAL_ROOT / "variant_a" / "variant_a_gen_stats.json"
    if not va_raw.exists():
        print(f"\n[Inv] === VARIANT A: Generating MAXIMUM raw geometry ({MAX_STEPS} steps, octree={MAX_OCTREE}, seed={SEED}) ===")
        entry = get_model_entry("hunyuan3d-2mv")
        prep_dir = EVAL_ROOT / "variant_a" / "prep_512"
        prep_dir.mkdir(parents=True, exist_ok=True)
        used: dict[str, PreparedViewImage] = {}
        for view in ("front", "left", "back", "right"):
            src = refs[view]
            rgba_out = prep_dir / f"{view}_rgba_512.png"
            prev_out = prep_dir / f"{view}_preview_512.png"
            orig_sz, rem_bg = _prepare_one_image(
                src_path=src, rgba_out=rgba_out, preview_out=prev_out,
                bg_mode=BackgroundIsolationMode.AUTO, border_ratio=0.15, target_size=512,
            )
            used[view] = PreparedViewImage(
                backend_view_key=view, source_slot=view, source_filename=src.name,
                input_rgba_path=str(rgba_out), preview_rgb_path=str(prev_out),
                original_size=orig_sz, output_size=(512, 512), used_background_removal=rem_bg,
            )
        bundle = PreparedReferenceBundle(model_id=entry.model_id, input_mode="multiview", used_views=used)
        params = GenerationParams(
            num_inference_steps=MAX_STEPS,
            octree_resolution=MAX_OCTREE,
            guidance_scale=CFG_SCALE,
            num_chunks=6000,
            use_flashvdm_decoder=False,
        )
        t0 = time.perf_counter()
        backend = Hunyuan3DLocalBackend(AI_PY, max_jobs_before_recycle=4, max_idle_rss_mb=12000.0)
        try:
            backend.load_model(entry, MODELS_DIR, low_vram_offload=False)
            gen_res = backend.generate_candidate(entry, bundle, params, SEED, va_raw)
            va_stats = {
                "ok": True,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "worker_result": gen_res if isinstance(gen_res, dict) else getattr(gen_res, "__dict__", str(gen_res)),
                "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024**2), 1),
            }
            va_meta_p.write_text(json.dumps(va_stats, indent=2, default=str), encoding="utf-8")
            print(f"[Inv] Variant A raw DONE in {va_stats['elapsed_s']}s -> {va_raw.stat().st_size / (1024**2):.1f} MB")
        finally:
            try:
                backend.unload_model()
            except Exception:
                pass
            backend.shutdown()
    else:
        print(f"[Inv] Reusing cached Variant A raw: {va_raw}")

    manifest["artifacts"]["variant_a_raw"] = str(va_raw)
    if va_meta_p.exists():
        manifest["timings"]["variant_a_raw"] = json.loads(va_meta_p.read_text(encoding="utf-8"))

    # Optimize Variant A raw into controlled 30K, 70K, and 150K game proxies (high-res source preserved untouched!)
    bl_exe = str(detect_blender_installations()[0].executable)
    br_holder: dict[str, BlenderBridge | None] = {"br": None}

    def _get_br() -> BlenderBridge:
        if br_holder["br"] is None or not br_holder["br"].is_connected:
            b = BlenderBridge()
            b.launch_and_connect(bl_exe, BlenderMode.BACKGROUND)
            br_holder["br"] = b
        return br_holder["br"]

    def _rel_br() -> None:
        if br_holder["br"] is not None:
            try:
                br_holder["br"].disconnect()
            except Exception:
                pass
            br_holder["br"] = None

    proxy_paths: dict[int, Path] = {}
    for target_tris in (30000, 70000, 150000):
        px_p = EVAL_ROOT / "variant_a" / f"variant_a_proxy_{target_tris // 1000}k.glb"
        proxy_paths[target_tris] = px_p
        if not px_p.exists():
            print(f"[Inv] Optimizing Variant A -> {target_tris:,} tris (reproject_surface=True)...")
            t0 = time.perf_counter()
            opt = _get_br().execute_tool(
                "optimize_regional_topology",
                {
                    "input_glb_path": str(va_raw),
                    "output_glb_path": str(px_p),
                    "target_triangles": int(target_tris),
                    "protection_zones": [],
                    "convert_flat_tris_to_quads": False,
                    "reproject_surface": True,
                    "export_normals": True,
                },
                timeout=360.0,
            )
            manifest["timings"][f"optimize_{target_tris // 1000}k"] = round(time.perf_counter() - t0, 2)
            print(f"  -> {opt.get('before_triangles'):,} -> {opt.get('after_triangles'):,} tris in {opt.get('elapsed_seconds')}s")
        manifest["artifacts"][f"variant_a_{target_tris // 1000}k"] = str(px_p)

    # ------------------------------------------------------------------
    # VARIANT B (No Marigold: 30K, 70K, 150K) & VARIANT C (With Marigold: 70K, 150K)
    # ------------------------------------------------------------------
    gm = GpuResourceManager()
    tex_jobs = [
        ("variant_b_30k", proxy_paths[30000], EVAL_ROOT / "variant_b" / "b_30k", False, False),
        ("variant_b_70k", proxy_paths[70000], EVAL_ROOT / "variant_b" / "b_70k", False, False),
        ("variant_b_150k", proxy_paths[150000], EVAL_ROOT / "variant_b" / "b_150k", False, False),
        ("variant_c_70k", proxy_paths[70000], EVAL_ROOT / "variant_c" / "c_70k", True, True),
        ("variant_c_150k", proxy_paths[150000], EVAL_ROOT / "variant_c" / "c_150k", True, True),
    ]
    for label, px_glb, out_d, mg_lt, mg_ap in tex_jobs:
        final_glb = out_d / "06_textured_pbr.glb"
        if not final_glb.exists():
            print(f"\n[Inv] === {label.upper()} (marigold_delight={mg_lt}, marigold_appearance={mg_ap}, mv={MV_STEPS}s/{MV_RES}px -> {OUT_TEX_RES}px) ===")
            t0 = time.perf_counter()
            tres = run_desktop_texturing_stage(
                None,
                get_bridge=_get_br,
                release_blender=_rel_br,
                project=pm,
                asset_name=label,
                asset_category=AssetCategory.PROP,
                art_style="stylized_realistic",
                highres_glb_path=va_raw,
                working_proxy_glb_path=px_glb,
                output_dir=out_d,
                static_refs=list(pm.metadata.references),
                requested_resolution=OUT_TEX_RES,
                enable_ai_texturing=True,
                enable_marigold_delight=mg_lt,
                enable_marigold_appearance=mg_ap,
                seed=SEED,
                mvadapter_steps=MV_STEPS,
                mvadapter_resolution=MV_RES,
                texture_worker_python=TEX_PY,
                models_dir=MODELS_DIR,
                gpu_manager=gm,
                progress_cb=lambda m, p: print(f"  [{int(p*100):3d}%] {m}") if p in (0.05, 0.18, 0.56, 0.68, 0.74, 0.78, 0.90, 1.0) else None,
            )
            manifest["timings"][label] = round(time.perf_counter() - t0, 2)
            manifest["texturing_reports"][label] = {
                "texturing_mode": tres.get("texturing_mode"),
                "native_ai_resolution": tres.get("native_ai_resolution"),
                "output_texture_resolution": tres.get("output_texture_resolution"),
                "is_upscaled_from_native": tres.get("is_upscaled_from_native"),
                "marigold_delight_used": tres.get("marigold_delight_used"),
                "marigold_appearance_used": tres.get("marigold_appearance_used"),
                "marigold_peak_vram_mb": tres.get("marigold_peak_vram_mb"),
                "quality_report": tres.get("quality_report"),
                "reference_utilization": tres.get("reference_utilization"),
                "elapsed_seconds": tres.get("elapsed_seconds"),
            }
            (out_d / "texturing_summary.json").write_text(json.dumps(manifest["texturing_reports"][label], indent=2), encoding="utf-8")
            print(f"[Inv] {label} DONE in {manifest['timings'][label]}s")
        else:
            print(f"[Inv] Reusing cached {label}: {final_glb}")
            sum_p = out_d / "texturing_summary.json"
            if sum_p.exists():
                manifest["texturing_reports"][label] = json.loads(sum_p.read_text(encoding="utf-8"))
        manifest["artifacts"][label] = str(final_glb)

    # ------------------------------------------------------------------
    # VARIANT D (Procedural Precision) & VARIANT E (NEW Fidelity-First Hybrid)
    # ------------------------------------------------------------------
    comp_jobs = [
        ("variant_d_proc_70k", Path(manifest["artifacts"]["variant_b_70k"]), EVAL_ROOT / "variant_d" / "d_proc_70k", "procedural_precision", 70000),
        ("variant_e_hybrid_b70k", Path(manifest["artifacts"]["variant_b_70k"]), EVAL_ROOT / "variant_e" / "e_hybrid_b70k", "fidelity_first_hybrid", 70000),
        ("variant_e_hybrid_b150k", Path(manifest["artifacts"]["variant_b_150k"]), EVAL_ROOT / "variant_e" / "e_hybrid_b150k", "fidelity_first_hybrid", 150000),
        ("variant_e_hybrid_c70k", Path(manifest["artifacts"]["variant_c_70k"]), EVAL_ROOT / "variant_e" / "e_hybrid_c70k", "fidelity_first_hybrid", 70000),
    ]
    for label, donor_glb, out_d, rec_mode, t_budget in comp_jobs:
        comp_glb = out_d / f"{label}_component_first.glb"
        if not comp_glb.exists():
            print(f"\n[Inv] === {label.upper()} (mode={rec_mode}, donor={donor_glb.parent.name}) ===")
            t0 = time.perf_counter()
            cres = run_autonomous_component_first(
                _get_br(),
                donor_glb,
                out_d,
                asset_name=label,
                asset_category=AssetCategory.PROP,
                construction_detail="detailed",
                quality_priority="visual_fidelity",
                reconstruction_mode=rec_mode,
                target_triangles=t_budget,
                texture_resolution=OUT_TEX_RES,
                enable_vlm=True,
                enable_segmentation=True,
                enable_material_harmonization=True,
                models_dir=MODELS_DIR,
                llama_server_path=LLAMA_EXE,
                gpu_manager=gm,
                reference_paths=refs,
                project=pm if label == "variant_e_hybrid_b70k" else None,
                progress_cb=lambda m, p: print(f"  [{int(p*100):3d}%] {m}"),
            )
            bl_rep = cres.get("blender_report") or {}
            manifest["timings"][label] = round(time.perf_counter() - t0, 2)
            manifest["provenance_by_variant"][label] = {
                "reconstruction_mode": rec_mode,
                "detected_archetype": cres.get("detected_archetype"),
                "original_triangles": bl_rep.get("original_triangles"),
                "preserved_original_triangles": bl_rep.get("preserved_original_triangles"),
                "procedural_triangles": bl_rep.get("procedural_triangles"),
                "geometry_retention_pct": bl_rep.get("geometry_retention_pct"),
                "unique_triangles": bl_rep.get("unique_triangles"),
                "rendered_triangles": bl_rep.get("rendered_triangles"),
                "component_provenance": bl_rep.get("component_provenance"),
                "empty_parent_glb_path": cres.get("empty_parent_glb_path"),
                "d13_validation": cres.get("d13_validation"),
            }
            (out_d / "provenance_summary.json").write_text(json.dumps(manifest["provenance_by_variant"][label], indent=2), encoding="utf-8")
            print(f"[Inv] {label} DONE: retained={bl_rep.get('geometry_retention_pct')}% ({bl_rep.get('preserved_original_triangles')} AI / {bl_rep.get('procedural_triangles')} proc)")
        else:
            print(f"[Inv] Reusing cached {label}: {comp_glb}")
            ps_p = out_d / "provenance_summary.json"
            if ps_p.exists():
                manifest["provenance_by_variant"][label] = json.loads(ps_p.read_text(encoding="utf-8"))
        manifest["artifacts"][label] = str(comp_glb)
        ep_p = out_d / f"{label}_empty_parent.glb"
        if ep_p.exists():
            manifest["artifacts"][f"{label}_empty_parent"] = str(ep_p)

    _rel_br()

    # Godot 4.7.2 headless import smoke check on Variant E variants
    if GODOT_EXE.exists():
        for gk in ("variant_e_hybrid_b70k", "variant_e_hybrid_b150k", "variant_e_hybrid_c70k", "variant_b_70k"):
            gp = Path(manifest["artifacts"][gk])
            if gp.exists():
                gv = run_godot_headless_import_smoke(gp, GODOT_EXE)
                manifest["godot_checks"][gk] = {"ok": bool(gv.godot_engine_import_ok), "errors": list(gv.godot_errors), "tris": int(gv.imported_triangle_count)}
                print(f"[Inv] Godot smoke {gk}: ok={gv.godot_engine_import_ok} errs={len(gv.godot_errors)} tris={gv.imported_triangle_count}")

    _save_manifest(manifest)

    # ------------------------------------------------------------------
    # PHASE 2 — Material & Geometry Visual Metrics Audit across ALL variants
    # ------------------------------------------------------------------
    print("\n[Inv] === PHASE 2: Computing Material & Geometry Provenance Audit ===")
    audit_targets: dict[str, Path] = {
        "original_d12": ORIG_D12_GLB,
        "current_d13_procedural": CUR_D13_GLB,
        "variant_a_raw_640": va_raw,
        "variant_a_30k": proxy_paths[30000],
        "variant_a_70k": proxy_paths[70000],
        "variant_a_150k": proxy_paths[150000],
        "variant_b_30k": Path(manifest["artifacts"]["variant_b_30k"]),
        "variant_b_70k": Path(manifest["artifacts"]["variant_b_70k"]),
        "variant_b_150k": Path(manifest["artifacts"]["variant_b_150k"]),
        "variant_c_70k": Path(manifest["artifacts"]["variant_c_70k"]),
        "variant_c_150k": Path(manifest["artifacts"]["variant_c_150k"]),
        "variant_d_proc_70k": Path(manifest["artifacts"]["variant_d_proc_70k"]),
        "variant_e_hybrid_b70k": Path(manifest["artifacts"]["variant_e_hybrid_b70k"]),
        "variant_e_hybrid_b150k": Path(manifest["artifacts"]["variant_e_hybrid_b150k"]),
        "variant_e_hybrid_c70k": Path(manifest["artifacts"]["variant_e_hybrid_c70k"]),
    }
    audit_out: dict[str, Any] = {}
    for k, p in audit_targets.items():
        if p and p.exists():
            audit_out[k] = _audit_glb_visual_metrics(p, ref_front_path=refs["front"])
            bc_s = audit_out[k].get("base_color_stats") or {}
            nm_s = audit_out[k].get("normal_stats") or {}
            print(f"  {k:24s} tris={audit_out[k]['triangles']:8,d} tex={audit_out[k]['max_tex_res']:4d} uv_p95={audit_out[k]['uv_stretch_p95']} sat={bc_s.get('mean_saturation')} dE={bc_s.get('global_palette_delta_e_vs_front_ref')} nrm_e={nm_s.get('normal_gradient_energy')}")

    # Explicit Marigold before-vs-after diff summary
    b70 = audit_out.get("variant_b_70k", {}).get("base_color_stats", {})
    c70 = audit_out.get("variant_c_70k", {}).get("base_color_stats", {})
    marigold_delta = {
        "sat_b70_vs_c70": [b70.get("mean_saturation"), c70.get("mean_saturation")],
        "luma_std_b70_vs_c70": [b70.get("luma_std"), c70.get("luma_std")],
        "albedo_lap_var_b70_vs_c70": [b70.get("albedo_detail_lap_var"), c70.get("albedo_detail_lap_var")],
        "delta_e_vs_front_ref_b70_vs_c70": [b70.get("global_palette_delta_e_vs_front_ref"), c70.get("global_palette_delta_e_vs_front_ref")],
    }
    full_audit = {
        "variants": audit_out,
        "marigold_before_after_70k": marigold_delta,
        "provenance_by_variant": manifest["provenance_by_variant"],
        "texturing_reports": manifest["texturing_reports"],
        "godot_checks": manifest["godot_checks"],
        "timings": manifest["timings"],
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    (EVAL_ROOT / "provenance_audit.json").write_text(json.dumps(full_audit, indent=2), encoding="utf-8")
    print(f"\n[Inv] ALL DONE in {full_audit['elapsed_total_s']}s -> {EVAL_ROOT / 'provenance_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
