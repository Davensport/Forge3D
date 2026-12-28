"""Live Wave 2A Verification: Universal VLM + 3D Scaffold + Transferable Builders + Linked Motion.

Runs purely from neutral-renamed reference images (`view_{front,back,left,right}.png`)
and the Phase 2 benchmark raw scaffold (`steps_50_oct_380_s42.glb`) — ZERO original
Test_U02 project files modified, ZERO object-specific archetypes or names!

Outputs to H:\\Forge3D\\Evaluation\\d13_production\\wave2a_universal_test\\:
  - understanding_plan.json / component_detection_report.json / companion json
  - UniversalAsset_component_first.{glb,blend}
  - UniversalAsset_empty_parent.glb
  - isolated_components/*.glb
  - viewport screenshots (full 3/4, front, back, left, right, empty parent, exploded,
    individual isolated components, and 0°/90°/180°/270° linked crank/bucket/rope motion!)
  - wave2a_report.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")

# Isolate settings inside a temp config dir so real %APPDATA%\Forge3D\settings.json is untouched
_TMP_CFG = tempfile.mkdtemp(prefix="forge3d_wave2a_cfg_")
os.environ["FORGE3D_CONFIG_DIR"] = _TMP_CFG

ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\d13_production")
NEUTRAL_REFS_DIR = EVAL_ROOT / "neutral_test_u02_refs"
SCAFFOLD_GLB = EVAL_ROOT / "phase2_benchmarks" / "meshes" / "steps_50_oct_380_s42.glb"
OUT_DIR = EVAL_ROOT / "wave2a_universal_test"
SHOTS_DIR = OUT_DIR / "shots"
MODELS_DIR = Path(r"H:\Forge3D\Models")
LLAMA_EXE = Path(r"D:\llama.cpp\llama-server.exe")


def _img_diff_pct(a_path: Path, b_path: Path) -> float:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        return 100.0
    d = np.mean(np.abs(a - b), axis=2)
    return round(float(np.mean(d > 8.0) * 100.0), 2)


def _save_vp_shot(vp, path: Path, *, yaw: float = 35.0, pitch: float = 18.0, dist_scale: float = 1.0, mode: str = "material", target=None) -> None:
    from PySide6.QtWidgets import QApplication

    vp.set_shading_mode(mode)
    vp.camera.yaw_deg = yaw
    vp.camera.pitch_deg = pitch
    if target is not None:
        vp.camera.target = list(target)
    vp.camera.distance = max(0.8, vp.camera.distance * dist_scale) if dist_scale != 1.0 else vp.camera.distance
    vp.update()
    QApplication.processEvents()
    vp.repaint()
    QApplication.processEvents()
    img = vp.grabFramebuffer()
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path))


def _make_contact_sheet(paths_labels: list[tuple[Path, str]], out_path: Path, cols: int = 2) -> None:
    from PIL import Image, ImageDraw

    if not paths_labels:
        return
    imgs = [(Image.open(p).convert("RGB"), lbl) for p, lbl in paths_labels if p.exists()]
    if not imgs:
        return
    tw, th = 640, 400
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for i, (im, lbl) in enumerate(imgs):
        r, c = divmod(i, cols)
        resized = im.resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(resized, (c * tw, r * (th + 28) + 28))
        draw.text((c * tw + 10, r * (th + 28) + 7), lbl, fill=(235, 240, 245))
    sheet.save(str(out_path))


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)

    refs = {
        slot: NEUTRAL_REFS_DIR / f"view_{slot}.png"
        for slot in ("front", "back", "left", "right")
        if (NEUTRAL_REFS_DIR / f"view_{slot}.png").exists()
    }
    print(f"[Wave2A] Refs: {list(refs.keys())}, Scaffold: {SCAFFOLD_GLB.exists()}")
    if len(refs) < 4 or not SCAFFOLD_GLB.exists():
        print("[Wave2A] ERROR: Missing neutral refs or scaffold GLB.")
        return 1

    if "--shots-only" in sys.argv and (OUT_DIR / "build" / "UniversalAsset_component_first.glb").exists():
        from forge3d.components.assembly_graph import ComponentWorkspaceManager
        from forge3d.project.manager import ProjectManager

        proj_folder = OUT_DIR / "project_parent" / "UniversalAsset_Test"
        pm = ProjectManager.open(proj_folder)
        asm_files = sorted((pm.root_dir / "assemblies").glob("*/assembly.json"), key=lambda p: p.stat().st_mtime)
        if not asm_files:
            asm_files = sorted((pm.root_dir / "assemblies").glob("*.json"), key=lambda p: p.stat().st_mtime)
        latest_asm = ComponentWorkspaceManager(pm).load_assembly(asm_files[-1]) if asm_files else None
        comp_meta = json.loads((OUT_DIR / "build" / "UniversalAsset_component_first.forge3d_modular.json").read_text(encoding="utf-8"))
        res = {
            "ok": True,
            "detected_archetype": comp_meta.get("detected_archetype"),
            "modular_glb_path": str(OUT_DIR / "build" / "UniversalAsset_component_first.glb"),
            "empty_parent_glb_path": str(OUT_DIR / "build" / "UniversalAsset_empty_parent.glb"),
            "understanding_plan": comp_meta.get("understanding_plan") or {},
            "blender_report": comp_meta.get("blender_report") or {},
            "assembly_json_path": str(asm_files[-1]) if asm_files else "",
            "assembly_id": latest_asm.assembly_id if latest_asm else "",
        }
    else:
        from forge3d.blender.bridge import BlenderBridge
        from forge3d.blender.detector import detect_blender_installations
        from forge3d.components.component_first_runner import run_autonomous_component_first
        from forge3d.config.settings import AppSettings
        from forge3d.core.models import AssetCategory, BlenderMode
        from forge3d.project.manager import ProjectManager

        settings = AppSettings.load()
        bl_exe = settings.blender_executable or ""
        if not bl_exe or not Path(bl_exe).exists():
            insts = detect_blender_installations()
            bl_exe = str(insts[0].executable) if insts else ""
        if not bl_exe:
            print("[Wave2A] ERROR: Blender 5.2 not found.")
            return 1

        proj_parent = OUT_DIR / "project_parent"
        proj_parent.mkdir(parents=True, exist_ok=True)
        proj_folder = proj_parent / "UniversalAsset_Test"
        if (proj_folder / "project.json").exists():
            pm = ProjectManager.open(proj_folder)
        else:
            pm = ProjectManager.create(proj_parent, name="UniversalAsset_Test")

        print(f"[Wave2A] Starting Blender 5.2 bridge: {bl_exe}")
        bridge = BlenderBridge()
        bridge.launch_and_connect(bl_exe, BlenderMode.BACKGROUND)
        try:
            res = run_autonomous_component_first(
                bridge,
                SCAFFOLD_GLB,
                OUT_DIR / "build",
                asset_name="UniversalAsset",
                asset_category=AssetCategory.PROP,
                construction_detail="detailed",
                quality_priority="balanced",
                target_triangles=70000,
                texture_resolution=2048,
                enable_vlm=True,
                enable_segmentation=True,
                enable_material_harmonization=True,
                models_dir=MODELS_DIR,
                llama_server_path=LLAMA_EXE,
                reference_paths=refs,
                project=pm,
                progress_cb=lambda m, f: print(f"  [{int(f*100):3d}%] {m}"),
            )
        finally:
            try:
                bridge.disconnect()
            except Exception:
                pass

    print(f"[Wave2A] Runner ok={res.get('ok')} archetype={res.get('detected_archetype')} elapsed={res.get('elapsed_seconds')}s")
    bl_rep = res.get("blender_report") or {}
    asm_glb = Path(res["modular_glb_path"])
    empty_glb = Path(res.get("empty_parent_glb_path") or "")
    u_plan = res.get("understanding_plan") or {}
    u_comps = u_plan.get("universal_components") or []
    linked = u_plan.get("linked_motion_drivers") or []
    print(f"[Wave2A] Universal comps: {len(u_comps)}, linked_drivers: {len(linked)}, unique_tris={bl_rep.get('unique_triangles')}, rendered_tris={bl_rep.get('rendered_triangles')}")
    for uc in u_comps:
        print(f"  - {uc['key']:24s} cap={uc['capability_family']:24s} mat={uc['material_kind']:12s} obs={uc['observed_status']:8s} conf={uc['confidence']:.2f} sup={uc['geometric_support_ratio']:.3f}")

    # Capture real-GPU desktop viewport shots including isolation, empty parent, exploded & linked motion!
    from PySide6.QtWidgets import QApplication, QMessageBox
    from unittest.mock import patch
    from forge3d.components.assembly_graph import ComponentWorkspaceManager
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
        vp.load_model(str(asm_glb))
        vp.set_show_pivots(True)
        QApplication.processEvents()
        vp.frame_model()
        base_dist = vp.camera.distance
        base_target = list(vp.camera.target)

        # Full views
        vp.set_show_pivots(False)
        vp.set_submesh_visibility(None)
        vp.set_submesh_transforms(None)
        vp.set_explode_factor(0.0)
        _save_vp_shot(vp, SHOTS_DIR / "01_full_3q_front.png", yaw=35.0, pitch=18.0, target=base_target)
        vp.camera.distance = base_dist
        _save_vp_shot(vp, SHOTS_DIR / "02_full_front.png", yaw=0.0, pitch=8.0, target=base_target)
        vp.camera.distance = base_dist
        _save_vp_shot(vp, SHOTS_DIR / "03_full_left.png", yaw=90.0, pitch=10.0, target=base_target)
        vp.camera.distance = base_dist
        _save_vp_shot(vp, SHOTS_DIR / "04_full_back.png", yaw=180.0, pitch=14.0, target=base_target)
        vp.camera.distance = base_dist
        _save_vp_shot(vp, SHOTS_DIR / "05_wireframe_3q.png", yaw=35.0, pitch=18.0, mode="wireframe", target=base_target)
        vp.camera.distance = base_dist
        vp.set_show_pivots(True)
        _save_vp_shot(vp, SHOTS_DIR / "06_pivots_sockets.png", yaw=35.0, pitch=18.0, mode="material", target=base_target)
        vp.set_show_pivots(False)

        # Exploded 45%
        vp.camera.distance = base_dist * 1.25
        vp.set_explode_factor(0.45)
        _save_vp_shot(vp, SHOTS_DIR / "07_exploded_45pct.png", yaw=35.0, pitch=18.0, mode="material", target=base_target)
        vp.set_explode_factor(0.0)
        vp.camera.distance = base_dist

        # Empty parent GLB
        if empty_glb.exists():
            vp.load_model(str(empty_glb))
            vp.frame_model()
            _save_vp_shot(vp, SHOTS_DIR / "08_empty_parent_clean.png", yaw=35.0, pitch=18.0, mode="material")
            vp.load_model(str(asm_glb))
            vp.frame_model()
            base_dist = vp.camera.distance
            base_target = list(vp.camera.target)

        # Reload assembly graph into MainWindow & test isolation + linked motion!
        mgr = ComponentWorkspaceManager(pm)
        asm_path_s = res.get("assembly_json_path") or ""
        if not asm_path_s and res.get("assembly_id"):
            asm_path_s = str(mgr.assembly_json_path(res["assembly_id"]))
        asm_graph = mgr.load_assembly(asm_path_s) if (asm_path_s and Path(asm_path_s).exists()) else None
        win._assembly_graph = asm_graph
        iso_shots: list[tuple[Path, str]] = []
        iso_diffs: dict[str, float] = {}
        if asm_graph is not None:
            from forge3d.components.assembly_graph import resolve_component_glb_nodes

            for cid, node in list(asm_graph.nodes.items())[:8]:
                owned = resolve_component_glb_nodes(asm_graph, cid, vp.submesh_names, include_descendants=False)
                if not owned:
                    continue
                vp.set_submesh_visibility(set(owned))
                p = SHOTS_DIR / f"iso_{node.name.lower().replace(' ', '_')[:22]}.png"
                vp.camera.distance = base_dist
                _save_vp_shot(vp, p, yaw=35.0, pitch=18.0, target=base_target)
                diff = _img_diff_pct(SHOTS_DIR / "01_full_3q_front.png", p)
                iso_diffs[node.name] = diff
                iso_shots.append((p, f"{node.name} ({node.triangle_count}t, diff={diff:.1f}%)"))
            vp.set_submesh_visibility(None)

        # Linked motion preview: 0°, 90°, 180°, 270°
        motion_shots: list[tuple[Path, str]] = []
        motion_diffs: dict[str, float] = {}
        vp.camera.distance = base_dist * 0.95
        for deg in (0, 90, 180, 270):
            t_val = deg / 360.0
            win._on_articulation_preview_requested(t_val)
            p = SHOTS_DIR / f"motion_{deg:03d}deg.png"
            _save_vp_shot(vp, p, yaw=22.0, pitch=14.0, target=base_target)
            motion_shots.append((p, f"Crank/Shaft {deg} deg (t={t_val:.2f})"))
        for deg in (90, 180, 270):
            motion_diffs[f"{deg}_vs_0"] = _img_diff_pct(SHOTS_DIR / "motion_000deg.png", SHOTS_DIR / f"motion_{deg:03d}deg.png")
        vp.set_submesh_transforms(None)

        _make_contact_sheet(
            [
                (SHOTS_DIR / "01_full_3q_front.png", "Assembled 3/4 Front"),
                (SHOTS_DIR / "02_full_front.png", "Assembled Front"),
                (SHOTS_DIR / "03_full_left.png", "Assembled Side (Left)"),
                (SHOTS_DIR / "04_full_back.png", "Assembled Back"),
                (SHOTS_DIR / "06_pivots_sockets.png", "Pivots & Sockets"),
                (SHOTS_DIR / "07_exploded_45pct.png", "Exploded 45%"),
                (SHOTS_DIR / "08_empty_parent_clean.png", "Clean Empty Parent"),
                (SHOTS_DIR / "05_wireframe_3q.png", "Wireframe 3/4"),
            ],
            OUT_DIR / "sheet_wave2a_overview.png",
            cols=4,
        )
        _make_contact_sheet(iso_shots, OUT_DIR / "sheet_wave2a_isolated.png", cols=4)
        _make_contact_sheet(motion_shots, OUT_DIR / "sheet_wave2a_linked_motion.png", cols=4)

        gl_err = int(getattr(vp, "_last_gl_error", 0))
        win.close()

    report = {
        "ok": bool(res.get("ok")),
        "detected_archetype": res.get("detected_archetype"),
        "universal_component_count": len(u_comps),
        "linked_driver_count": len(linked),
        "unique_triangles": bl_rep.get("unique_triangles"),
        "rendered_triangles": bl_rep.get("rendered_triangles"),
        "instancing_savings_tris": int(bl_rep.get("rendered_triangles", 0)) - int(bl_rep.get("unique_triangles", 0)),
        "isolation_diffs_pct": iso_diffs,
        "linked_motion_diffs_pct": motion_diffs,
        "last_gl_error": gl_err,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "artifacts": {
            "assembled_glb": str(asm_glb),
            "empty_parent_glb": str(empty_glb),
            "overview_sheet": str(OUT_DIR / "sheet_wave2a_overview.png"),
            "isolated_sheet": str(OUT_DIR / "sheet_wave2a_isolated.png"),
            "linked_motion_sheet": str(OUT_DIR / "sheet_wave2a_linked_motion.png"),
        },
        "d12_attribution": u_plan.get("d12_attribution", {}),
    }
    (OUT_DIR / "wave2a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Wave2A] REPORT:", json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
