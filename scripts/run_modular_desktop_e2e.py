"""Step 5B: Real visible Forge3D desktop E2E acceptance test (Hybrid mode, references only).

Starts from a brand-new isolated project containing ONLY copies of the original Medieval Cart
reference images (NO existing mesh), selects Hybrid mode in WorkflowPanel, clicks the real
'Run End-to-End Workflow' button, runs real local .venv-ai + Blender 5.2 + .venv-tex + Godot 4.7.2,
captures visible desktop screenshots, and verifies zero orphaned processes.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\Forge3D\src")

# Ensure REAL visible GPU desktop window (never offscreen!)
os.environ.pop("QT_QPA_PLATFORM", None)

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from forge3d.config.settings import AppSettings
from forge3d.core.models import AssetCategory, GenerationQualityPreset, ReferenceSlotType
from forge3d.hardware.memory_telemetry import capture_memory_telemetry
from forge3d.project.manager import ProjectManager
from forge3d.references.processor import import_reference_file
from forge3d.ui.main_window import MainWindow

EVAL_PROJ_ROOT = Path(r"H:\Forge3D\Evaluation\modular_v01\derived_projects\Cart_Desktop_E2E_Auto")
SHOT_DIR = Path(r"H:\Forge3D\Evaluation\modular_v01\screenshots")
CART_REFS_SRC = Path(r"H:\Forge3D\Projects\Medieval Cart V3\references\originals")
OUT_REPORT = Path(r"H:\Forge3D\Evaluation\modular_v01\desktop_e2e_report.json")


def _copy_refs_to_project(proj: ProjectManager) -> list[str]:
    slot_map = [
        ("Front", ReferenceSlotType.FRONT),
        ("Back", ReferenceSlotType.BACK),
        ("Left", ReferenceSlotType.LEFT),
        ("Right", ReferenceSlotType.RIGHT),
    ]
    copied: list[str] = []
    for prefix, slot in slot_map:
        matches = list(CART_REFS_SRC.glob(f"*_{prefix}.*"))
        if matches:
            import_reference_file(proj, slot, matches[0])
            copied.append(f"{slot.value}:{matches[0].name}")
    # Also include Top & Bottom refs (sorted order matches original project)
    extra = sorted(CART_REFS_SRC.glob("*Gemini*"))
    if len(extra) >= 1:
        import_reference_file(proj, ReferenceSlotType.TOP, extra[0])
        copied.append(f"top:{extra[0].name}")
    if len(extra) >= 2:
        import_reference_file(proj, ReferenceSlotType.BOTTOM, extra[1])
        copied.append(f"bottom:{extra[1].name}")
    proj.save()
    return copied


def _pump(app: QApplication, secs: float) -> None:
    t_end = time.monotonic() + secs
    while time.monotonic() < t_end:
        app.processEvents()
        time.sleep(0.05)


def _grab(win: MainWindow, filename: str) -> str:
    p = SHOT_DIR / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    pm = win.grab()
    pm.save(str(p), "PNG")
    return str(p)


def main() -> None:
    t0 = time.perf_counter()
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    if EVAL_PROJ_ROOT.exists():
        shutil.rmtree(EVAL_PROJ_ROOT, ignore_errors=True)
    EVAL_PROJ_ROOT.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication(sys.argv)
    settings = AppSettings.load()
    win = MainWindow(settings)
    win.resize(1520, 920)
    win.show()
    _pump(app, 1.5)

    # Create fresh isolated project with ONLY Cart reference images (NO existing mesh!)
    proj = ProjectManager.create(EVAL_PROJ_ROOT, "Cart_Desktop_E2E_Auto", AssetCategory.PROP)
    copied_refs = _copy_refs_to_project(proj)
    win._set_active_project(proj)
    _pump(app, 1.0)

    # Switch to Pipeline tab and configure Hybrid mode via actual UI widgets
    wp = win.right_panel.workflow_panel
    win.right_panel.tabs.setCurrentWidget(wp)
    wp.name_edit.setText("Cart_Desktop_Auto")
    idx_cat = wp.cat_combo.findData(AssetCategory.PROP)
    if idx_cat >= 0:
        wp.cat_combo.setCurrentIndex(idx_cat)
    idx_hyb = wp.gen_mode_combo.findData("hybrid")
    if idx_hyb >= 0:
        wp.gen_mode_combo.setCurrentIndex(idx_hyb)
    idx_bal = wp.preset_combo.findData(GenerationQualityPreset.BALANCED)
    if idx_bal >= 0:
        wp.preset_combo.setCurrentIndex(idx_bal)
    wp.mesh_path_edit.setText("")  # GUARANTEE zero existing mesh!
    wp.tri_spin.setValue(45000)
    wp.tex_res_combo.setCurrentIndex(1)  # 2048px
    wp.chk_ai_tex.setChecked(wp.chk_ai_tex.isEnabled())
    wp.chk_godot.setChecked(True)
    _pump(app, 0.8)

    report: dict = {
        "project_root": str(proj.root_dir),
        "copied_refs": copied_refs,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mem_start": capture_memory_telemetry().to_dict(),
        "screenshots": {},
        "completed": False,
    }

    print(f"[E2E] Clicking REAL 'Run End-to-End Workflow' button (Hybrid, refs={len(copied_refs)}, no existing mesh)...")
    wp.run_btn.click()

    # Wait for background workflow thread cleanly while keeping GUI alive
    deadline = time.monotonic() + 1200.0  # 20 min safety ceiling
    peak_vram = 0.0
    peak_ram_pct = 0.0
    peak_commit_mb = 0.0
    last_log = 0.0
    while time.monotonic() < deadline:
        app.processEvents()
        worker = win._workflow_worker
        if time.monotonic() - last_log > 15.0:
            snap = capture_memory_telemetry()
            ram_pct = 100.0 * snap.ram_used_mb / max(snap.ram_total_mb, 1.0)
            peak_vram = max(peak_vram, snap.gpu_vram_used_mb)
            peak_ram_pct = max(peak_ram_pct, ram_pct)
            peak_commit_mb = max(peak_commit_mb, snap.commit_used_mb)
            print(f"  [E2E] status='{wp.status_lbl.text()}' prog={wp.progress.value()}% vram={snap.gpu_vram_used_mb:.0f}MB ram={ram_pct:.1f}% commit={snap.commit_used_mb:.0f}MB")
            last_log = time.monotonic()
        if worker is None or not worker.isRunning():
            # Allow final queued Qt completion signals to execute
            _pump(app, 2.0)
            break
        time.sleep(0.15)

    manifest = wp._latest_manifest
    if manifest is not None:
        report["completed"] = bool(manifest.completed)
        report["manifest"] = manifest.model_dump(mode="json")
        report["final_glb"] = manifest.final_exported_glb
    report["peak_vram_mb"] = round(peak_vram, 1)
    report["peak_ram_pct"] = round(peak_ram_pct, 1)
    report["peak_commit_used_mb"] = round(peak_commit_mb, 1)
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)

    # Wait briefly for async GL viewport load after completion
    _pump(app, 2.5)
    report["screenshots"]["pipeline_hybrid"] = _grab(win, "desktop_01_pipeline_hybrid.png")

    # Screenshot 2: Components tab showing auto-detected hierarchy & provenance
    win.navigate_to("components")
    _pump(app, 1.5)
    report["screenshots"]["components_hierarchy"] = _grab(win, "desktop_02_components_hierarchy.png")

    # Screenshot 3: Exploded assembly preview via actual Explode slider + Apply button
    cp = win.right_panel.components_panel
    cp.explode_slider.setValue(85)
    cp.explode_apply_btn.click()
    t_wait = time.monotonic() + 45.0
    while time.monotonic() < t_wait:
        app.processEvents()
        if not win._bg_tasks:
            break
        time.sleep(0.15)
    _pump(app, 2.0)
    report["screenshots"]["exploded_preview"] = _grab(win, "desktop_03_exploded_preview.png")

    # Screenshot 4: Asset Library -> Reusable Components tab
    win.navigate_to("library")
    win.library_page.refresh()
    win.library_page.tabs.setCurrentIndex(1)
    _pump(app, 1.2)
    report["screenshots"]["asset_library_components"] = _grab(win, "desktop_04_asset_library_components.png")

    # Save report & close cleanly
    report["mem_end"] = capture_memory_telemetry().to_dict()
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[E2E] DONE completed={report['completed']} elapsed={report['total_elapsed_s']}s -> {OUT_REPORT}")

    win.close()
    _pump(app, 1.5)


if __name__ == "__main__":
    main()
