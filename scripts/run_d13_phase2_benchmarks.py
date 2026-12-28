"""FORGE3D D13 Phase 2 — Controlled Single-Variable GPU Benchmark Matrix.

Benchmarks the installed standard Hunyuan3D-2mv FP16 checkpoint on RTX 4070 Ti SUPER:
  - Sweep A (Inference Steps): octree=380, cfg=5.0, seed=42, steps=[25, 50, 75, 100]
  - Sweep B (Octree Resolution): steps=50, cfg=5.0, seed=42, octree=[256, 380, 512, 640]
  - Sweep C (Multi-Candidate Selection): steps=30, octree=380, cfg=5.0, seeds=[42, 143, 244]

Every mesh is generated from identical preprocessed neutral Test_U02 references.
Saves incremental JSON + Markdown report + real Blender 5.2 comparison contact sheets under:
  H:\\Forge3D\\Evaluation\\d13_production\\phase2_benchmarks\\
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import psutil
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import (
    AssetCategory,
    BackgroundIsolationMode,
    BlenderMode,
    GenerationQualityPreset,
    ReferenceSlotType,
)
from forge3d.generation.backends.base import GenerationOOMError
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.generation.candidate_evaluator import (
    _compute_mesh_health_and_detail,
    compute_reference_silhouette_ious,
    evaluate_and_rank_candidates,
)
from forge3d.generation.preprocessor import _prepare_one_image
from forge3d.generation.schemas import (
    GenerationParams,
    PreparedReferenceBundle,
    PreparedViewImage,
)
from forge3d.models.catalog import get_model_entry

OUT_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production\phase2_benchmarks")
MESH_DIR = OUT_ROOT / "meshes"
EVAL_DIR = OUT_ROOT / "eval"
SHEETS_DIR = OUT_ROOT / "sheets"
MODELS_DIR = Path(r"H:\Forge3D\Models")
AI_PY = REPO_ROOT / ".venv-ai" / "Scripts" / "python.exe"
BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
NEUTRAL_REFS = Path(r"H:\Forge3D\Evaluation\d13_production\neutral_test_u02_refs")


def _prepare_bundle(model_entry, prep_dir: Path) -> tuple[PreparedReferenceBundle, dict[str, Path]]:
    prep_dir.mkdir(parents=True, exist_ok=True)
    ref_map: dict[str, Path] = {}
    used: dict[str, PreparedViewImage] = {}
    for view in ("front", "left", "back", "right"):
        src = NEUTRAL_REFS / f"view_{view}.png"
        if not src.exists():
            raise FileNotFoundError(f"Neutral reference missing: {src}")
        ref_map[view] = src
        rgba_out = prep_dir / f"{view}_rgba_512.png"
        prev_out = prep_dir / f"{view}_preview_512.png"
        if not rgba_out.exists():
            orig_sz, rem_bg = _prepare_one_image(
                src_path=src,
                rgba_out=rgba_out,
                preview_out=prev_out,
                bg_mode=BackgroundIsolationMode.AUTO,
                border_ratio=0.15,
                target_size=512,
            )
        else:
            with Image.open(src) as im:
                orig_sz = im.size
            rem_bg = True
        used[view] = PreparedViewImage(
            backend_view_key=view,
            source_slot=view,
            source_filename=src.name,
            input_rgba_path=str(rgba_out),
            preview_rgb_path=str(prev_out),
            original_size=orig_sz,
            output_size=(512, 512),
            used_background_removal=rem_bg,
        )
    bundle = PreparedReferenceBundle(model_id=model_entry.model_id, input_mode="multiview", used_views=used)
    return bundle, ref_map


def _chunk_for_octree(octree: int) -> int:
    if octree >= 640:
        return 6000
    if octree >= 512:
        return 8000
    if octree >= 380:
        return 16000
    return 10000


def _save_json(data: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "benchmark_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_markdown(data: dict[str, Any]) -> None:
    lines = [
        "# FORGE3D D13 Phase 2 — Controlled GPU Benchmark Results",
        "",
        f"- **Model**: `{data.get('model_id')}` (`hunyuan3d-dit-v2-mv/model.fp16.safetensors`, non-Turbo)",
        f"- **GPU**: RTX 4070 Ti SUPER (16 GB VRAM) | 32 GB DDR5 RAM",
        f"- **Preprocessed Inputs**: 4 neutral views (`front/left/back/right`), `512×512`, `border_ratio=0.15`, `GrabCut`",
        "",
    ]
    for section_key, title in (
        ("sweep_a_steps", "## Sweep A — Inference Steps (octree=380, cfg=5.0, seed=42)"),
        ("sweep_b_octree", "## Sweep B — Octree Resolution (steps=50, cfg=5.0, seed=42)"),
        ("sweep_c_candidates", "## Sweep C — Multi-Candidate Pre-Texture Ranking (steps=30, octree=380, cfg=5.0)"),
    ):
        rows = data.get(section_key) or []
        if not rows:
            continue
        lines.extend([
            title,
            "",
            "| Run | Status | Total (s) | Diff (s) | Extract (s) | Peak VRAM (MB) | Sys RAM (MB) | Raw Tris | Islands | Float% | Lap p90 | IoU F | IoU B | IoU L | IoU R | Mean IoU | Composite |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in rows:
            ious = r.get("silhouette_iou_by_view") or {}
            lines.append(
                f"| `{r.get('label')}` | {r.get('status')} | {r.get('total_seconds', 0):.1f} | "
                f"{r.get('diffusion_seconds', 0):.1f} | {r.get('extraction_seconds', 0):.1f} | "
                f"{r.get('peak_vram_mb', 0):.0f} | {r.get('sys_ram_used_mb', 0):.0f} | "
                f"{r.get('raw_triangles', 0):,} | {r.get('disconnected_islands', 0)} | "
                f"{r.get('floating_island_ratio', 0)*100:.2f}% | {r.get('laplacian_detail_p90', 0):.5f} | "
                f"{ious.get('front', 0):.3f} | {ious.get('back', 0):.3f} | {ious.get('left', 0):.3f} | {ious.get('right', 0):.3f} | "
                f"{r.get('silhouette_iou_mean', 0):.3f} | **{r.get('composite_score', 0):.3f}** |"
            )
        lines.append("")
    (OUT_ROOT / "benchmark_results.md").write_text("\n".join(lines), encoding="utf-8")


def _make_contact_sheet(
    title: str,
    entries: list[dict[str, Any]],
    views: list[str],
    out_path: Path,
    cell_w: int = 380,
    cell_h: int = 380,
) -> None:
    if not entries:
        return
    hdr_h = 46
    row_lbl_h = 34
    cols = len(views)
    rows = len(entries)
    W = cols * cell_w + (cols + 1) * 10
    H = hdr_h + rows * (cell_h + row_lbl_h + 10) + 10
    canvas = Image.new("RGB", (W, H), (22, 25, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("segoeui.ttf", 20)
        f_lbl = ImageFont.truetype("segoeui.ttf", 14)
    except Exception:
        f_title = ImageFont.load_default()
        f_lbl = ImageFont.load_default()

    draw.text((14, 12), title, fill=(230, 236, 244), font=f_title)
    for ri, ent in enumerate(entries):
        y0 = hdr_h + ri * (cell_h + row_lbl_h + 10)
        lbl = ent["label_text"]
        draw.text((14, y0 + 8), lbl, fill=(130, 210, 198) if ent.get("highlight") else (200, 208, 220), font=f_lbl)
        render_map = ent.get("renders") or {}
        for ci, vn in enumerate(views):
            x0 = 10 + ci * (cell_w + 10)
            y_img = y0 + row_lbl_h
            rp = render_map.get(vn)
            if rp and Path(rp).exists():
                im = Image.open(rp).convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y_img))
            else:
                draw.rectangle((x0, y_img, x0 + cell_w, y_img + cell_h), fill=(36, 40, 48))
                draw.text((x0 + 16, y_img + cell_h // 2), f"Missing {vn}", fill=(180, 120, 120), font=f_lbl)
            draw.rectangle((x0, y_img, x0 + cell_w, y_img + cell_h), outline=(60, 68, 78), width=1)
            draw.text((x0 + 8, y_img + 6), vn.upper(), fill=(220, 228, 238), font=f_lbl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def _render_clay_sheet_views(bridge: BlenderBridge, glb_path: Path, out_dir: Path, views: list[str], res: int = 512) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge.execute_tool("reset_scene", {}, timeout=30.0)
    bridge.execute_tool("import_model", {"path": str(glb_path.resolve()), "merge_vertices": False, "import_shading": "NORMALS"}, timeout=120.0)
    res_d = bridge.execute_tool(
        "render_inspection_suite",
        {
            "output_dir": str(out_dir.resolve()),
            "views": views,
            "passes": ["clay"],
            "resolution": max(512, int(res)),
            "camera_type": "ORTHO",
            "transparent_bg": False,
        },
        timeout=240.0,
    )
    out_map: dict[str, str] = {}
    files = (res_d or {}).get("files") or (res_d or {}).get("rendered_files") or {}
    for vn in views:
        if isinstance(files, dict):
            val = files.get(vn)
            if isinstance(val, dict) and val.get("clay") and Path(val["clay"]).exists():
                out_map[vn] = str(val["clay"])
                continue
            if isinstance(val, str) and Path(val).exists():
                out_map[vn] = val
                continue
        for pat in (f"clay_{vn}.png", f"{vn}_clay.png", f"{vn}.png", f"clay/{vn}.png"):
            cand = out_dir / pat
            if cand.exists():
                out_map[vn] = str(cand)
                break
        if vn not in out_map:
            hits = list(out_dir.rglob(f"*{vn}*.png"))
            if hits:
                out_map[vn] = str(hits[0])
    return out_map


def main() -> int:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    entry = get_model_entry("hunyuan3d-2mv")
    assert entry is not None, "hunyuan3d-2mv not found in catalog"
    bundle, ref_map = _prepare_bundle(entry, OUT_ROOT / "prepared_refs")

    res_path = OUT_ROOT / "benchmark_results.json"
    if res_path.exists():
        results: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "model_id": entry.model_id,
            "checkpoint": entry.checkpoint_rel_path,
            "sweep_a_steps": [],
            "sweep_b_octree": [],
            "sweep_c_candidates": [],
        }

    def _find_existing(key: str, label: str) -> dict[str, Any] | None:
        return next((r for r in results.get(key, []) if r.get("label") == label and r.get("status") == "ok" and Path(r.get("glb_path", "")).exists()), None)

    backend = Hunyuan3DLocalBackend(AI_PY, max_jobs_before_recycle=12, max_idle_rss_mb=12000.0)
    try:
        def _run_one(group_key: str, label: str, steps: int, octree: int, seed: int, cfg: float = 5.0) -> dict[str, Any]:
            existing = _find_existing(group_key, label)
            if existing is not None:
                print(f"[SKIP] {group_key}/{label} already complete: {existing['total_seconds']}s", flush=True)
                return existing

            glb_out = MESH_DIR / f"{label}.glb"
            chunks = _chunk_for_octree(octree)
            params = GenerationParams(
                model_id=entry.model_id,
                asset_category=AssetCategory.PROP,
                quality_preset=GenerationQualityPreset.CUSTOM,
                num_inference_steps=steps,
                guidance_scale=cfg,
                octree_resolution=octree,
                num_chunks=chunks,
                seed=seed,
                input_mode="multiview",
                use_flashvdm_decoder=False,
            )
            print(f"\n[RUN] {group_key}/{label}: steps={steps} octree={octree} chunks={chunks} cfg={cfg} seed={seed}", flush=True)
            t0 = time.perf_counter()
            row: dict[str, Any] = {
                "label": label,
                "steps": steps,
                "octree_resolution": octree,
                "num_chunks": chunks,
                "guidance_scale": cfg,
                "seed": seed,
                "glb_path": str(glb_out),
            }
            try:
                if not backend.is_model_loaded(entry.model_id):
                    backend.load_model(entry, MODELS_DIR, low_vram_offload=False)
                gen_res = backend.generate_candidate(entry, bundle, params, seed, glb_out)
                vm = psutil.virtual_memory()
                row.update({
                    "status": "ok",
                    "total_seconds": round(float(gen_res.get("duration_seconds", time.perf_counter() - t0)), 2),
                    "diffusion_seconds": round(float(gen_res.get("inference_seconds", 0.0)), 2),
                    "extraction_seconds": round(float(gen_res.get("mesh_extraction_seconds", 0.0)), 2),
                    "peak_vram_mb": round(float(gen_res.get("peak_vram_mb", 0.0)), 1),
                    "worker_rss_mb": round(float((gen_res.get("memory_telemetry") or {}).get("worker_rss_mb", 0.0)), 1),
                    "sys_ram_used_mb": round(vm.used / (1024**2), 1),
                    "raw_vertices": int(gen_res.get("vertex_count", 0)),
                    "raw_triangles": int(gen_res.get("triangle_count", 0)),
                })
                print(
                    f"[OK] {label}: {row['total_seconds']:.1f}s (diff={row['diffusion_seconds']:.1f}s, "
                    f"ext={row['extraction_seconds']:.1f}s) | tris={row['raw_triangles']:,} | peak_vram={row['peak_vram_mb']:.0f}MB",
                    flush=True,
                )
            except GenerationOOMError as exc:
                vm = psutil.virtual_memory()
                row.update({
                    "status": "oom_recovered",
                    "error": str(exc)[:600],
                    "total_seconds": round(time.perf_counter() - t0, 2),
                    "sys_ram_used_mb": round(vm.used / (1024**2), 1),
                })
                print(f"[OOM RECOVERED] {label}: {exc}", flush=True)
                try:
                    backend.unload_model()
                except Exception:
                    pass
                backend.shutdown()
            except Exception as exc:
                row.update({
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}"[:600],
                    "total_seconds": round(time.perf_counter() - t0, 2),
                })
                print(f"[ERROR] {label}: {exc}", flush=True)
            results[group_key] = [r for r in results[group_key] if r.get("label") != label]
            results[group_key].append(row)
            _save_json(results)
            return row

        # Sweep A: Inference steps (fixed octree=380, cfg=5.0, seed=42)
        for st in (25, 50, 75, 100):
            _run_one("sweep_a_steps", f"steps_{st}_oct_380_s42", steps=st, octree=380, seed=42)

        # Sweep B: Octree resolution (fixed steps=50, cfg=5.0, seed=42)
        for oc in (256, 380, 512, 640):
            lbl = f"steps_50_oct_{oc}_s42"
            if oc == 380:
                src_a = _find_existing("sweep_a_steps", "steps_50_oct_380_s42")
                if src_a is not None and not _find_existing("sweep_b_octree", lbl):
                    dup = dict(src_a)
                    dup["label"] = lbl
                    results["sweep_b_octree"].append(dup)
                    _save_json(results)
                    continue
            _run_one("sweep_b_octree", lbl, steps=50, octree=oc, seed=42)

        # Sweep C: Multi-candidate ranking (steps=30, octree=380, seeds 42, 143, 244)
        for sd in (42, 143, 244):
            _run_one("sweep_c_candidates", f"cand_steps_30_oct_380_s{sd}", steps=30, octree=380, seed=sd)
    finally:
        try:
            backend.unload_model()
        except Exception:
            pass
        backend.shutdown()

    # Phase 2 Evaluation & Contact Sheets inside Blender 5.2 (after AI worker VRAM is 100% freed!)
    print("\n[EVAL] Launching Blender 5.2 for silhouette IoU & clay comparison sheets…", flush=True)
    bridge = BlenderBridge()
    try:
        bridge.launch_and_connect(BLENDER_EXE, BlenderMode.BACKGROUND)
        for gkey in ("sweep_a_steps", "sweep_b_octree"):
            sheet_entries = []
            for row in sorted(results.get(gkey, []), key=lambda x: (x["steps"], x["octree_resolution"])):
                if row.get("status") != "ok":
                    continue
                gp = Path(row["glb_path"])
                if not gp.exists():
                    continue
                hd = _compute_mesh_health_and_detail(gp)
                ious, mean_iou = compute_reference_silhouette_ious(
                    bridge, gp, ref_map, EVAL_DIR / row["label"], render_resolution=512
                )
                nf = max(1, int(hd["triangle_count"]))
                nm_r = float(hd["non_manifold_edges"]) / float(nf)
                dg_r = float(hd["degenerate_faces"]) / float(nf)
                fl_r = float(hd["floating_island_ratio"])
                topo_score = round(max(0.0, 1.0 - min(1.0, nm_r * 25.0 + dg_r * 40.0 + fl_r * 2.5 + max(0, int(hd["disconnected_islands"]) - 3) * 0.04)), 4)
                det_norm = round(min(1.0, float(hd["laplacian_detail_p90"]) / 0.008), 4)
                comp = round(0.62 * mean_iou + 0.23 * topo_score + 0.15 * det_norm, 4)
                row.update({
                    "non_manifold_edges": int(hd["non_manifold_edges"]),
                    "degenerate_faces": int(hd["degenerate_faces"]),
                    "disconnected_islands": int(hd["disconnected_islands"]),
                    "floating_island_ratio": fl_r,
                    "laplacian_detail_p90": float(hd["laplacian_detail_p90"]),
                    "silhouette_iou_by_view": ious,
                    "silhouette_iou_mean": mean_iou,
                    "topology_score": topo_score,
                    "detail_score": det_norm,
                    "composite_score": comp,
                })
                renders = _render_clay_sheet_views(
                    bridge, gp, EVAL_DIR / f"{row['label']}_clay", ["front", "right", "front_right_3q", "back"], res=512
                )
                sheet_entries.append({
                    "label_text": f"{row['label']}  |  {row['total_seconds']:.1f}s  |  {row['raw_triangles']:,} tris  |  VRAM {row['peak_vram_mb']:.0f}MB  |  IoU {mean_iou:.3f}  |  Score {comp:.3f}",
                    "renders": renders,
                })
            _save_json(results)
            if sheet_entries:
                sname = "sweep_a_steps_comparison.png" if gkey == "sweep_a_steps" else "sweep_b_octree_comparison.png"
                stitle = "D13 Phase 2 Sweep A — Inference Steps (octree=380, cfg=5.0, seed=42)" if gkey == "sweep_a_steps" else "D13 Phase 2 Sweep B — Octree Resolution (steps=50, cfg=5.0, seed=42)"
                _make_contact_sheet(stitle, sheet_entries, ["front", "right", "front_right_3q", "back"], SHEETS_DIR / sname)

        # Sweep C ranking using production candidate_evaluator.py
        c_list = [
            (i, int(r["seed"]), Path(r["glb_path"]))
            for i, r in enumerate(results.get("sweep_c_candidates", []))
            if r.get("status") == "ok" and Path(r["glb_path"]).exists()
        ]
        if c_list:
            ranked = evaluate_and_rank_candidates(c_list, ref_map, EVAL_DIR / "sweep_c_rank", bridge=bridge, render_resolution=512)
            by_seed = {s.seed: s for s in ranked}
            sheet_c = []
            for s in ranked:
                row = next((r for r in results["sweep_c_candidates"] if int(r["seed"]) == s.seed), None)
                if row:
                    row.update(s.model_dump(mode="json"))
                    row["raw_triangles"] = s.triangle_count
                renders = _render_clay_sheet_views(
                    bridge, Path(s.glb_path), EVAL_DIR / f"cand_s{s.seed}_clay", ["front", "right", "front_right_3q", "back"], res=512
                )
                star = " [SELECTED BEST]" if s.selected else ""
                sheet_c.append({
                    "label_text": f"Rank #{s.rank}{star}  seed={s.seed}  |  {s.triangle_count:,} tris  |  IoU {s.silhouette_iou_mean:.3f}  |  Topo {s.topology_score:.3f}  |  Composite {s.composite_score:.3f}",
                    "renders": renders,
                    "highlight": s.selected,
                })
            _make_contact_sheet("D13 Phase 2 Sweep C — Multi-Candidate Pre-Texture Ranking", sheet_c, ["front", "right", "front_right_3q", "back"], SHEETS_DIR / "sweep_c_candidates_comparison.png")
    finally:
        bridge.disconnect(graceful=True)

    _save_json(results)
    _write_markdown(results)
    print(f"\n[DONE] Saved report to {OUT_ROOT / 'benchmark_results.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
