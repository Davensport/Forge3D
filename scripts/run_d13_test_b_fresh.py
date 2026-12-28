"""D13 Acceptance Test B: Completely Fresh End-to-End Generation via Real Production Pipeline.

Inputs:
  - ONLY the 4 neutral-renamed reference images (`neutral_test_u02_refs/view_{front,back,left,right}.png`)
  - Neutral project name `NeutralAsset_B01`
  - Generic category `AssetCategory.PROP`
  - NO existing mesh, NO manual classification, NO asset-specific code!

Pipeline exercised live:
  1. Hunyuan3D-2mv 3-candidate generation (STANDARD 30 steps / 380^3) + deterministic ranking
  2. High-res source preservation + adaptive proxy optimization
  3. xatlas UV unwrap + Cycles GPU high-to-low baking (2048px)
  4. Sequential MV-Adapter IG2MV SDXL -> Marigold-IID Lighting delighting -> Marigold-IID Appearance PBR
  5. Autonomous Component-First (live Qwen3-VL-8B + 3D scaffold validation + universal builders)
  6. Separate high-res source export + LOD0/LOD1/LOD2 generation
  7. D13 automated visual/functional validation + local Qwen3-VL-8B visual defect review
  8. Godot 4.7.2 headless import smoke + Vulkan Forward+ 3x3 inspection sheet
  9. Real-GPU desktop PBR viewport sheets (overview, isolated components, empty parent, linked motion, LODs)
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
_TMP_CFG = tempfile.mkdtemp(prefix="forge3d_test_b_cfg_")
os.environ["FORGE3D_CONFIG_DIR"] = _TMP_CFG

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production")
NEUTRAL_REFS = EVAL_ROOT / "neutral_test_u02_refs"
OUT_DIR = EVAL_ROOT / "test_b_fresh"
SHOTS_DIR = OUT_DIR / "shots"
MODELS_DIR = Path(r"H:\Forge3D\Models")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")
AI_PY = ROOT / ".venv-ai" / "Scripts" / "python.exe"
TEX_PY = ROOT / ".venv-tex" / "Scripts" / "python.exe"
LLAMA_EXE = Path(r"D:\llama.cpp\llama-server.exe")


def _img_diff_pct(a_path: Path, b_path: Path) -> float:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        return 100.0
    return round(float(np.mean(np.mean(np.abs(a - b), axis=2) > 8.0) * 100.0), 2)


def _save_vp_shot(vp, path: Path, *, yaw: float = 35.0, pitch: float = 18.0, mode: str = "material", target=None) -> None:
    from PySide6.QtWidgets import QApplication

    vp.set_shading_mode(mode)
    vp.camera.yaw_deg = yaw
    vp.camera.pitch_deg = pitch
    if target is not None:
        vp.camera.target = list(target)
    vp.update()
    QApplication.processEvents()
    vp.repaint()
    QApplication.processEvents()
    path.parent.mkdir(parents=True, exist_ok=True)
    vp.grabFramebuffer().save(str(path))


def _make_contact_sheet(items: list[tuple[Path, str]], out_path: Path, cols: int = 4) -> None:
    from PIL import Image, ImageDraw

    valid = [(Image.open(p).convert("RGB"), lbl) for p, lbl in items if p.exists()]
    if not valid:
        return
    tw, th = 640, 400
    rows = (len(valid) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (22, 24, 28))
    dr = ImageDraw.Draw(sheet)
    for i, (im, lbl) in enumerate(valid):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, r * (th + 28) + 28))
        dr.text((c * tw + 10, r * (th + 28) + 7), lbl, fill=(235, 240, 245))
    sheet.save(str(out_path))


def main() -> int:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)

    from forge3d.blender.detector import detect_blender_installations
    from forge3d.core.models import AssetCategory, GenerationQualityPreset, ReferenceSlotType
    from forge3d.evaluation.inspection_sheet import generate_inspection_sheet
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.inspection.d13_validator import run_local_vlm_visual_review
    from forge3d.pipeline.asset_workflow import AssetWorkflowConfig, AssetWorkflowRunner
    from forge3d.project.manager import ProjectManager
    from forge3d.references.processor import import_reference_file

    bl_exe = Path(detect_blender_installations()[0].executable)
    proj_parent = OUT_DIR / "project_parent"
    proj_parent.mkdir(parents=True, exist_ok=True)
    proj_name = f"NeutralAsset_B01_{int(time.time())}"
    pm = ProjectManager.create(proj_parent, name=proj_name, asset_category=AssetCategory.PROP)

    slot_map = [
        (ReferenceSlotType.FRONT, NEUTRAL_REFS / "view_front.png"),
        (ReferenceSlotType.BACK, NEUTRAL_REFS / "view_back.png"),
        (ReferenceSlotType.LEFT, NEUTRAL_REFS / "view_left.png"),
        (ReferenceSlotType.RIGHT, NEUTRAL_REFS / "view_right.png"),
    ]
    for slot, rpath in slot_map:
        item = import_reference_file(pm, slot, rpath)
        pm.metadata.references.append(item)
    pm.save()
    print(f"[TestB] Created fresh neutral project '{pm.root_dir}' with 4 neutral refs.")

    cfg = AssetWorkflowConfig(
        asset_name="NeutralAsset_B01",
        asset_category=AssetCategory.PROP,
        generation_mode="autonomous_component_first",
        construction_detail="detailed",
        quality_priority="balanced",
        quality_preset=GenerationQualityPreset.STANDARD,
        seed=42,
        candidate_count=3,
        keep_all_candidates=True,
        target_triangles=70000,
        texture_resolution=2048,
        enable_vlm_understanding=True,
        enable_semantic_segmentation=True,
        enable_material_harmonization=True,
        enable_safe_repair=True,
        enable_optimize_and_uv=True,
        enable_bake_and_texture=True,
        enable_ai_texturing=True,
        enable_marigold_delight=True,
        enable_marigold_appearance=True,
        export_source_highres=True,
        generate_lods=True,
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
    manifest = runner.run(
        pm,
        cfg,
        progress_cb=lambda _m, msg, f: print(f"  [{int(f*100):3d}%] {msg}"),
    )
    print(f"[TestB] Pipeline completed={manifest.completed} exported={manifest.final_exported_glb}")

    exp_glb = Path(manifest.final_exported_glb)
    empty_glb = Path(manifest.empty_parent_glb_path) if manifest.empty_parent_glb_path else Path("")

    # 1. Godot 4.7.2 Vulkan 3x3 inspection sheet
    sheet_3x3 = OUT_DIR / "test_b_godot_3x3_inspection.png"
    stats_lines = [
        f"Mode: {manifest.modular_assembly_summary.get('detected_archetype', 'standard')} | Preset: STANDARD (30s/380^3) | Candidates: 3",
        f"Exported: {exp_glb.name} | Tex: {manifest.texturing_mode} @ 2048px (Marigold delight+appearance)",
        f"D13 QC: export={manifest.d13_validation.get('technical_export_ok')} visual={manifest.d13_validation.get('visual_quality_status')} func={manifest.d13_validation.get('functional_quality_status')}",
    ]
    if GODOT_EXE.exists() and exp_glb.exists():
        generate_inspection_sheet(
            exp_glb,
            sheet_3x3,
            asset_name="NeutralAsset_B01 (D13 Test B)",
            subtitle="Fresh Autonomous Generation — Zero Existing Mesh / Zero Manual Classification",
            stats_lines=stats_lines,
            godot_exe=GODOT_EXE,
            tile_size=640,
        )

    # 2. Desktop real-GPU PBR viewport sheets (overview, isolated, linked motion, LODs)
    iso_diffs: dict[str, float] = {}
    motion_diffs: dict[str, float] = {}
    gl_err = 0
    if exp_glb.exists():
        from PySide6.QtWidgets import QApplication, QMessageBox
        from forge3d.components.assembly_graph import ComponentWorkspaceManager, resolve_component_glb_nodes
        from forge3d.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            win = MainWindow()
            win.resize(1440, 900)
            win.show()
            QApplication.processEvents()
            win._set_active_project(pm)
            QApplication.processEvents()
            vp = win.viewport_panel.viewport
            vp.shutdown_async_loaders()
            vp.load_model(str(exp_glb))
            vp.frame_model()
            base_dist = vp.camera.distance
            base_target = list(vp.camera.target)

            vp.set_submesh_visibility(None)
            vp.set_submesh_transforms(None)
            vp.set_explode_factor(0.0)
            _save_vp_shot(vp, SHOTS_DIR / "01_full_3q.png", yaw=35.0, pitch=18.0, target=base_target)
            vp.camera.distance = base_dist
            _save_vp_shot(vp, SHOTS_DIR / "02_full_front.png", yaw=0.0, pitch=8.0, target=base_target)
            vp.camera.distance = base_dist
            _save_vp_shot(vp, SHOTS_DIR / "03_full_side.png", yaw=90.0, pitch=10.0, target=base_target)
            vp.camera.distance = base_dist
            _save_vp_shot(vp, SHOTS_DIR / "04_full_back.png", yaw=180.0, pitch=14.0, target=base_target)
            vp.camera.distance = base_dist
            _save_vp_shot(vp, SHOTS_DIR / "05_wireframe.png", yaw=35.0, pitch=18.0, mode="wireframe", target=base_target)
            vp.camera.distance = base_dist * 1.25
            vp.set_explode_factor(0.45)
            _save_vp_shot(vp, SHOTS_DIR / "06_exploded_45.png", yaw=35.0, pitch=18.0, mode="material", target=base_target)
            vp.set_explode_factor(0.0)
            vp.camera.distance = base_dist
            _save_vp_shot(vp, SHOTS_DIR / "07_solid.png", yaw=35.0, pitch=18.0, mode="solid", target=base_target)

            if empty_glb.exists():
                vp.load_model(str(empty_glb))
                vp.frame_model()
                _save_vp_shot(vp, SHOTS_DIR / "08_empty_parent.png", yaw=35.0, pitch=18.0, mode="material")
                vp.load_model(str(exp_glb))
                vp.frame_model()
                base_dist = vp.camera.distance
                base_target = list(vp.camera.target)

            _make_contact_sheet(
                [
                    (SHOTS_DIR / "01_full_3q.png", "Desktop PBR 3/4"),
                    (SHOTS_DIR / "02_full_front.png", "Desktop Front"),
                    (SHOTS_DIR / "03_full_side.png", "Desktop Side"),
                    (SHOTS_DIR / "04_full_back.png", "Desktop Back"),
                    (SHOTS_DIR / "05_wireframe.png", "Wireframe"),
                    (SHOTS_DIR / "06_exploded_45.png", "Exploded 45%"),
                    (SHOTS_DIR / "07_solid.png", "Solid Clay"),
                    (SHOTS_DIR / "08_empty_parent.png", "Clean Empty Parent"),
                ],
                OUT_DIR / "test_b_desktop_overview.png",
                cols=4,
            )

            # Isolation shots
            asm_files = sorted((pm.root_dir / "assemblies").glob("*/assembly.json"), key=lambda p: p.stat().st_mtime)
            if not asm_files:
                asm_files = sorted((pm.root_dir / "assemblies").glob("*.json"), key=lambda p: p.stat().st_mtime)
            asm_graph = ComponentWorkspaceManager(pm).load_assembly(asm_files[-1]) if asm_files else None
            win._assembly_graph = asm_graph
            iso_items: list[tuple[Path, str]] = []
            if asm_graph is not None:
                for cid, node in list(asm_graph.nodes.items())[:8]:
                    owned = resolve_component_glb_nodes(asm_graph, cid, vp.submesh_names, include_descendants=False)
                    if not owned:
                        continue
                    vp.set_submesh_visibility(set(owned))
                    vp.camera.distance = base_dist
                    sp = SHOTS_DIR / f"iso_{node.name.lower().replace(' ', '_')[:20]}.png"
                    _save_vp_shot(vp, sp, yaw=35.0, pitch=18.0, target=base_target)
                    df = _img_diff_pct(SHOTS_DIR / "01_full_3q.png", sp)
                    iso_diffs[node.name] = df
                    iso_items.append((sp, f"{node.name} ({node.triangle_count}t, diff={df:.1f}%)"))
                vp.set_submesh_visibility(None)
                _make_contact_sheet(iso_items, OUT_DIR / "test_b_isolated_components.png", cols=4)

            # Linked motion shots
            mot_items: list[tuple[Path, str]] = []
            vp.camera.distance = base_dist * 0.95
            for deg in (0, 90, 180, 270):
                win._on_articulation_preview_requested(deg / 360.0)
                mp = SHOTS_DIR / f"motion_{deg:03d}.png"
                _save_vp_shot(vp, mp, yaw=22.0, pitch=14.0, target=base_target)
                mot_items.append((mp, f"Shaft/Crank {deg} deg"))
            for deg in (90, 180, 270):
                motion_diffs[f"{deg}_vs_0"] = _img_diff_pct(SHOTS_DIR / "motion_000.png", SHOTS_DIR / f"motion_{deg:03d}.png")
            vp.set_submesh_transforms(None)
            _make_contact_sheet(mot_items, OUT_DIR / "test_b_linked_motion.png", cols=4)

            # LOD comparison sheet
            lod_items: list[tuple[Path, str]] = []
            for lo in manifest.lod_outputs:
                lp = Path(lo["glb_path"])
                if not lp.exists():
                    continue
                vp.load_model(str(lp))
                vp.frame_model()
                sp = SHOTS_DIR / f"lod_{lo['lod']}.png"
                _save_vp_shot(vp, sp, yaw=35.0, pitch=18.0, mode="material")
                lod_items.append((sp, f"LOD{lo['lod']} ({lo['triangle_count']:,} tris)"))
            if lod_items:
                _make_contact_sheet(lod_items, OUT_DIR / "test_b_lod_comparison.png", cols=3)

            gl_err = int(getattr(vp, "_last_gl_error", 0))
            win.close()

    # 3. Local Qwen3-VL-8B visual defect review on rendered desktop views
    vlm_rev = run_local_vlm_visual_review(
        [SHOTS_DIR / "02_full_front.png", SHOTS_DIR / "03_full_side.png", SHOTS_DIR / "04_full_back.png", SHOTS_DIR / "01_full_3q.png"],
        models_dir=MODELS_DIR,
        llama_server_path=LLAMA_EXE,
    )

    report = {
        "completed": manifest.completed,
        "project_dir": str(pm.root_dir),
        "exported_glb": manifest.final_exported_glb,
        "source_highres_export_glb": manifest.source_highres_export_glb,
        "empty_parent_glb": manifest.empty_parent_glb_path,
        "editable_blend": manifest.editable_blend,
        "detected_archetype": manifest.modular_assembly_summary.get("detected_archetype"),
        "texturing_mode": manifest.texturing_mode,
        "candidate_scores": manifest.candidate_scores,
        "triangle_accounting": manifest.triangle_accounting,
        "lod_outputs": manifest.lod_outputs,
        "d13_validation": manifest.d13_validation,
        "godot_verification": manifest.godot_verification,
        "vlm_visual_review": vlm_rev,
        "isolation_diffs_pct": iso_diffs,
        "linked_motion_diffs_pct": motion_diffs,
        "runtime_parameters_log": manifest.runtime_parameters_log,
        "fallbacks_triggered": manifest.fallbacks_triggered,
        "memory_snapshots": manifest.memory_snapshots,
        "stage_timings": [{"stage": s.stage_id, "status": s.status, "elapsed_s": s.elapsed_seconds, "msg": s.message} for s in manifest.stages],
        "last_gl_error": gl_err,
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
    }
    (OUT_DIR / "test_b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[TestB] DONE elapsed=", report["elapsed_total_s"], "s | archetype=", report["detected_archetype"], "| godot_ok=", report["godot_verification"].get("godot_engine_import_ok"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
