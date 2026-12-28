"""Fast Step 2 re-verification for Test D (3 unfamiliar assets) & Test B LOD2 polish.

Reuses the ALREADY generated 60K-triangle 2K Marigold-delit `stage6_texturing/06_textured_pbr.glb`
from each of Unfamiliar_D01, D02, D03 (zero 27-minute regeneration needed!) and re-runs:
  - `run_autonomous_component_first` (live Qwen3-VL-8B + Blender 5.2)
  - `run_d13_asset_validation`
  - Godot 4.7.2 headless import smoke
  - Desktop real-GPU PBR contact sheet `test_d_comparison_sheet_fixed.png`
Plus re-runs `generate_mesh_lods` on Test B's exported GLB with the LOD2 polish fix and saves
an updated `test_b_lod_comparison.png`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
os.environ["FORGE3D_CONFIG_DIR"] = tempfile.mkdtemp(prefix="forge3d_td_fix_")

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production")
TD_ROOT = EVAL_ROOT / "test_d_unfamiliar"
TB_ROOT = EVAL_ROOT / "test_b_fresh"
MODELS_DIR = Path(r"H:\Forge3D\Models")
LLAMA_EXE = Path(r"D:\llama.cpp\llama-server.exe")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")


def main() -> int:
    t0 = time.perf_counter()
    from forge3d.blender.bridge import BlenderBridge
    from forge3d.blender.detector import detect_blender_installations
    from forge3d.components.component_first_runner import run_autonomous_component_first
    from forge3d.core.models import AssetCategory, BlenderMode
    from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke

    bl_exe = str(detect_blender_installations()[0].executable)
    br = BlenderBridge()
    br.launch_and_connect(bl_exe, BlenderMode.BACKGROUND)

    results = []
    shots_dir = TD_ROOT / "shots_fixed"
    shots_dir.mkdir(parents=True, exist_ok=True)
    try:
        for label in ("Unfamiliar_D01", "Unfamiliar_D02", "Unfamiliar_D03"):
            proj_dirs = sorted((TD_ROOT / "projects").glob(f"{label}_*"))
            if not proj_dirs:
                continue
            src_glbs = list(proj_dirs[-1].rglob("stage6_texturing/06_textured_pbr.glb"))
            if not src_glbs:
                continue
            src_glb = src_glbs[-1]
            neutral_dir = TD_ROOT / "neutral_refs" / label
            refs = {
                slot: p
                for slot in ("front", "back", "left", "right")
                for p in sorted(neutral_dir.glob(f"view_{slot}.*"))[:1]
            }
            out_dir = TD_ROOT / "reverified" / label
            res = run_autonomous_component_first(
                br,
                src_glb,
                out_dir,
                asset_name=label,
                asset_category=AssetCategory.PROP,
                construction_detail="detailed",
                target_triangles=60000,
                texture_resolution=2048,
                enable_vlm=True,
                enable_segmentation=True,
                enable_material_harmonization=False,
                models_dir=MODELS_DIR,
                llama_server_path=LLAMA_EXE,
                reference_paths=refs,
            )
            mod_glb = Path(res["modular_glb_path"])
            gv = run_godot_headless_import_smoke(mod_glb, GODOT_EXE)
            d13v = res.get("d13_validation") or {}
            entry = {
                "label": label,
                "source_textured_glb": str(src_glb),
                "final_glb": str(mod_glb),
                "skipped_split": bool(res.get("skipped_split")),
                "detected_archetype": res.get("detected_archetype"),
                "vlm_object_class": (res.get("understanding_plan") or {}).get("object_class", ""),
                "d13_validation": d13v,
                "godot_import_ok": bool(gv.godot_engine_import_ok),
                "godot_errors": list(gv.godot_errors),
                "elapsed_s": res.get("elapsed_seconds"),
            }
            print(f"[Reverify] {label}: skipped_split={entry['skipped_split']} arch={entry['detected_archetype']} class={entry['vlm_object_class']} tris={d13v.get('rendered_triangles')} export={d13v.get('technical_export_ok')} vis={d13v.get('visual_quality_status')} godot={entry['godot_import_ok']}")
            results.append(entry)

        # Also regenerate Test B LODs with the LOD2 thin-submesh polish fix!
        tb_glb = next((TB_ROOT / "project_parent").rglob("exports/NeutralAsset_B01_wf_*.glb"), None)
        tb_lods = []
        if tb_glb is not None and tb_glb.exists():
            # Skip _source_highres copy if matched
            cands = sorted(p for p in (TB_ROOT / "project_parent").rglob("exports/NeutralAsset_B01_wf_*.glb") if "source_highres" not in p.name)
            tb_glb = cands[-1]
            lod_res = br.execute_tool(
                "generate_mesh_lods",
                {
                    "input_glb_path": str(tb_glb),
                    "output_dir": str(TB_ROOT / "lods_polished"),
                    "asset_name": "NeutralAsset_B01",
                    "lod_ratios": [1.0, 0.50, 0.35],
                    "preserve_uv_seams": True,
                },
                timeout=180.0,
            )
            tb_lods = list(lod_res.get("lods") or [])
            print("[Reverify] Test B polished LODs:", [(x["lod"], x["triangle_count"]) for x in tb_lods])
    finally:
        br.disconnect()

    # Render desktop real-GPU PBR sheets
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

        sheet_items: list[tuple[Path, str]] = []
        for r in results:
            vp.load_model(r["final_glb"])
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
                sheet_items.append((sp, f"{r['label']} {tag} ({r['vlm_object_class']}, {r['d13_validation'].get('rendered_triangles', 0):,}t)"))

        if sheet_items:
            cols = 3
            rows = (len(sheet_items) + cols - 1) // cols
            tw, th = 640, 400
            sh = Image.new("RGB", (cols * tw, rows * (th + 28)), (22, 24, 28))
            dr = ImageDraw.Draw(sh)
            for i, (im_p, lbl) in enumerate(sheet_items):
                rr, cc = divmod(i, cols)
                sh.paste(Image.open(im_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (cc * tw, rr * (th + 28) + 28))
                dr.text((cc * tw + 10, rr * (th + 28) + 7), lbl, fill=(235, 240, 245))
            sh.save(str(TD_ROOT / "test_d_comparison_sheet_fixed.png"))

        if tb_lods:
            lod_items: list[tuple[Path, str]] = []
            for lo in tb_lods:
                vp.load_model(lo["glb_path"])
                vp.frame_model()
                vp.set_shading_mode("material")
                vp.camera.yaw_deg = 35.0
                vp.camera.pitch_deg = 18.0
                vp.update()
                QApplication.processEvents()
                vp.repaint()
                QApplication.processEvents()
                sp = TB_ROOT / "shots" / f"lod_polished_{lo['lod']}.png"
                vp.grabFramebuffer().save(str(sp))
                lod_items.append((sp, f"LOD{lo['lod']} ({lo['triangle_count']:,} tris)"))
            tw, th = 640, 400
            sh = Image.new("RGB", (3 * tw, th + 28), (22, 24, 28))
            dr = ImageDraw.Draw(sh)
            for i, (im_p, lbl) in enumerate(lod_items):
                sh.paste(Image.open(im_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 28))
                dr.text((i * tw + 10, 7), lbl, fill=(235, 240, 245))
            sh.save(str(TB_ROOT / "test_b_lod_comparison.png"))
        win.close()

    (TD_ROOT / "test_d_report_fixed.json").write_text(
        json.dumps({
            "note": "Pre-fix destructive failure preserved in test_d_comparison_sheet.png & test_d_report.json. Unseen user-provided blind asset remains reserved.",
            "results": results,
            "test_b_polished_lods": tb_lods,
            "elapsed_total_s": round(time.perf_counter() - t0, 2),
        }, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
