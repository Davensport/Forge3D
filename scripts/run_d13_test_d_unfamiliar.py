"""D13 Acceptance Test D: Three Distinct Unfamiliar Assets with Neutral Names.

Runs three non-specialized reference sets through the real production `AssetWorkflowRunner`
pipeline using strictly neutral filenames (`view_{front,back,left,right}.png`) and neutral
project names (`Unfamiliar_D01`, `Unfamiliar_D02`, `Unfamiliar_D03`) — zero asset-specific
archetypes, zero manual component labels!

Source reference sets (read-only copy; originals never modified):
  - D01: `Treasure Chest Test 2` (hinged/hardware container prop)
  - D02: `Phase2_Asymmetric_Benchmark` (asymmetric non-mechanical totem)
  - D03: `Scout Human Test` (humanoid character anatomy)

Outputs under H:\\Forge3D\\Evaluation\\d13_production\\test_d_unfamiliar\\:
  - Per-asset exported GLB, high-res source GLB, D13 validation, Godot import smoke
  - Desktop PBR viewport contact sheet (`test_d_comparison_sheet.png`)
  - `test_d_report.json` with honest failure/limitation notes
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
_TMP_CFG = tempfile.mkdtemp(prefix="forge3d_test_d_cfg_")
os.environ["FORGE3D_CONFIG_DIR"] = _TMP_CFG

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production")
OUT_DIR = EVAL_ROOT / "test_d_unfamiliar"
MODELS_DIR = Path(r"H:\Forge3D\Models")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")
AI_PY = ROOT / ".venv-ai" / "Scripts" / "python.exe"
TEX_PY = ROOT / ".venv-tex" / "Scripts" / "python.exe"

TEST_D_SETS = [
    ("Unfamiliar_D01", Path(r"H:\Forge3D\Projects\Treasure Chest Test 2"), "hinged_container_prop"),
    ("Unfamiliar_D02", Path(r"H:\Forge3D\Projects\Phase2_Asymmetric_Benchmark"), "asymmetric_totem"),
    ("Unfamiliar_D03", Path(r"H:\Forge3D\Projects\Scout Human Test"), "humanoid_character"),
]


def _stage_neutral_refs(src_proj: Path, dst_dir: Path) -> dict[str, Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_proj / "project.json").read_text(encoding="utf-8"))
    out: dict[str, Path] = {}
    for r in meta.get("references", []):
        slot = str(r.get("slot") or "").lower()
        if slot not in ("front", "back", "left", "right") or slot in out:
            continue
        rel = r.get("processed_rel_path") or r.get("original_rel_path")
        if not rel:
            continue
        sp = src_proj / rel
        if sp.exists():
            dp = dst_dir / f"view_{slot}{sp.suffix.lower()}"
            shutil.copy2(sp, dp)
            out[slot] = dp
    return out


def main() -> int:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shots_dir = OUT_DIR / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    from forge3d.blender.detector import detect_blender_installations
    from forge3d.core.models import AssetCategory, GenerationQualityPreset, ReferenceSlotType
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.pipeline.asset_workflow import AssetWorkflowConfig, AssetWorkflowRunner
    from forge3d.project.manager import ProjectManager
    from forge3d.references.processor import import_reference_file

    bl_exe = Path(detect_blender_installations()[0].executable)
    slot_enum = {
        "front": ReferenceSlotType.FRONT,
        "back": ReferenceSlotType.BACK,
        "left": ReferenceSlotType.LEFT,
        "right": ReferenceSlotType.RIGHT,
    }

    results: list[dict] = []
    sheet_items: list[tuple[Path, str]] = []

    for label, src_proj, eval_note in TEST_D_SETS:
        t0 = time.perf_counter()
        print(f"\n[TestD] === Running {label} (source category note for report only: {eval_note}) ===")
        neutral_dir = OUT_DIR / "neutral_refs" / label
        refs = _stage_neutral_refs(src_proj, neutral_dir)
        if len(refs) < 4:
            results.append({"label": label, "ok": False, "error": f"Only {len(refs)} canonical refs found."})
            continue

        proj_parent = OUT_DIR / "projects"
        proj_parent.mkdir(parents=True, exist_ok=True)
        pm = ProjectManager.create(proj_parent, name=f"{label}_{int(time.time())}", asset_category=AssetCategory.PROP)
        for slot, rp in refs.items():
            pm.metadata.references.append(import_reference_file(pm, slot_enum[slot], rp))
        pm.save()

        cfg = AssetWorkflowConfig(
            asset_name=label,
            asset_category=AssetCategory.PROP,
            generation_mode="autonomous_component_first",
            construction_detail="detailed",
            quality_priority="balanced",
            quality_preset=GenerationQualityPreset.STANDARD,
            seed=42,
            candidate_count=1,
            target_triangles=60000,
            texture_resolution=2048,
            enable_vlm_understanding=True,
            enable_semantic_segmentation=True,
            enable_material_harmonization=True,
            enable_safe_repair=True,
            enable_optimize_and_uv=True,
            enable_bake_and_texture=True,
            enable_ai_texturing=True,
            enable_marigold_delight=True,
            export_source_highres=True,
            generate_lods=False,
            enable_godot_verify=True,
        )
        runner = AssetWorkflowRunner(
            blender_exe=bl_exe,
            gpu_manager=GpuResourceManager(),
            godot_exe=GODOT_EXE if GODOT_EXE.exists() else None,
            ai_worker_python=AI_PY,
            models_dir=MODELS_DIR,
            texture_worker_python=TEX_PY,
        )
        try:
            manifest = runner.run(pm, cfg, progress_cb=lambda _m, msg, f: print(f"  [{int(f*100):3d}%] {msg}"))
            d_rep = {
                "label": label,
                "source_note": eval_note,
                "completed": manifest.completed,
                "exported_glb": manifest.final_exported_glb,
                "detected_archetype": manifest.modular_assembly_summary.get("detected_archetype", "standard"),
                "vlm_object_class": (manifest.understanding_plan or {}).get("object_class", ""),
                "texturing_mode": manifest.texturing_mode,
                "triangle_accounting": manifest.triangle_accounting,
                "d13_validation": manifest.d13_validation,
                "godot_import_ok": (manifest.godot_verification or {}).get("godot_engine_import_ok"),
                "fallbacks_triggered": manifest.fallbacks_triggered,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            print(f"[TestD] {label} DONE in {d_rep['elapsed_s']}s | class={d_rep['vlm_object_class']} | arch={d_rep['detected_archetype']} | export={d_rep['d13_validation'].get('technical_export_ok')} vis={d_rep['d13_validation'].get('visual_quality_status')} godot={d_rep['godot_import_ok']}")
            results.append(d_rep)
        except Exception as exc:
            print(f"[TestD] {label} FAILED: {exc}")
            results.append({"label": label, "source_note": eval_note, "completed": False, "error": str(exc), "elapsed_s": round(time.perf_counter() - t0, 2)})

    # Render desktop PBR screenshots for all completed Test D GLBs
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PIL import Image, ImageDraw
    from forge3d.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        win = MainWindow()
        win.resize(1280, 800)
        win.show()
        QApplication.processEvents()
        vp = win.viewport_panel.viewport
        vp.shutdown_async_loaders()
        for r in results:
            glb_s = r.get("exported_glb")
            if not glb_s or not Path(glb_s).exists():
                continue
            vp.load_model(glb_s)
            vp.frame_model()
            vp.set_shading_mode("material")
            for tag, yaw, pitch in [("front", 0.0, 10.0), ("3q", 35.0, 18.0), ("back", 180.0, 14.0)]:
                vp.camera.yaw_deg = yaw
                vp.camera.pitch_deg = pitch
                vp.update()
                QApplication.processEvents()
                vp.repaint()
                QApplication.processEvents()
                sp = shots_dir / f"{r['label']}_{tag}.png"
                vp.grabFramebuffer().save(str(sp))
                sheet_items.append((sp, f"{r['label']} {tag} ({r.get('vlm_object_class', '?')})"))
        win.close()

    if sheet_items:
        cols = 3
        rows = (len(sheet_items) + cols - 1) // cols
        tw, th = 640, 400
        sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (22, 24, 28))
        dr = ImageDraw.Draw(sheet)
        for i, (im_p, lbl) in enumerate(sheet_items):
            rr, cc = divmod(i, cols)
            sheet.paste(Image.open(im_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (cc * tw, rr * (th + 28) + 28))
            dr.text((cc * tw + 10, rr * (th + 28) + 7), lbl, fill=(235, 240, 245))
        sheet.save(str(OUT_DIR / "test_d_comparison_sheet.png"))

    report = {
        "note": "Unseen user-provided blind asset remains reserved for independent post-development validation.",
        "results": results,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    (OUT_DIR / "test_d_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
