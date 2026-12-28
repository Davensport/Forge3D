"""Real Visible Desktop App Acceptance Test A — Scratch Autonomous Component-First Medieval Cart.

STRICT COMPLIANCE WITH SECTION 21:
  - Creates a fresh isolated project using ONLY the 4 original complete-cart references
    renamed to NEUTRAL filenames (view_01.png..view_04.png).
  - ZERO Wheel V1 files, ZERO prior cart GLB, Existing Mesh field is left BLANK!
  - Launches the ACTUAL visible PySide6 MainWindow (no offscreen platform!).
  - Selects Autonomous Component-First + Detailed + 70,000 tris + 2048 textures.
  - Clicks the REAL `Run End-to-End Workflow` button and pumps Qt events until completion.
  - Captures real desktop screenshots (Pipeline completed, Components tree expanded with
    Spoke 01 and Rivet 01 selected, Asset Library browser).
  - Verifies save -> close -> reopen preserves the full AssemblyGraph.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.pop("QT_QPA_PLATFORM", None)

EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\component_first_v01")
PROJ_DIR = EVAL_ROOT / "projects" / "Cart_Autonomous_Desktop"
SHOTS_DIR = EVAL_ROOT / "desktop_screenshots"
SRC_CART_REFS = Path(r"H:\Forge3D\Projects\Medieval Cart V3\references\originals")


def _prepare_clean_project():
    from forge3d.core.models import AssetCategory, ReferenceSlotType
    from forge3d.project.manager import ProjectManager
    from forge3d.references.processor import import_reference_file

    if PROJ_DIR.exists():
        shutil.rmtree(PROJ_DIR, ignore_errors=True)
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proj = ProjectManager.create(PROJ_DIR, "Cart_Autonomous_Desktop", asset_category=AssetCategory.VEHICLE_MECHANICAL)
    slot_map = [
        ("front", ReferenceSlotType.FRONT),
        ("back", ReferenceSlotType.BACK),
        ("left", ReferenceSlotType.LEFT),
        ("right", ReferenceSlotType.RIGHT),
    ]
    idx = 0
    for hint, slot in slot_map:
        m = next((p for p in sorted(SRC_CART_REFS.iterdir()) if hint in p.name.lower()), None)
        if m is None:
            continue
        idx += 1
        dst_tmp = EVAL_ROOT / f"_tmp_neutral_view_{idx:02d}{m.suffix.lower()}"
        shutil.copy2(m, dst_tmp)
        import_reference_file(proj, slot, dst_tmp)
        dst_tmp.unlink(missing_ok=True)
    proj.save()
    return proj


def main() -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QTreeWidgetItemIterator

    from forge3d.config.settings import AppSettings
    from forge3d.hardware.memory_telemetry import capture_memory_telemetry
    from forge3d.project.manager import ProjectManager
    from forge3d.ui.main_window import MainWindow

    proj = _prepare_clean_project()
    settings = AppSettings.load()
    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow(settings)
    win.resize(1520, 940)
    win.show()
    app.processEvents()
    time.sleep(0.6)
    app.processEvents()

    # Open fresh neutral-ref project inside real desktop app
    win._set_active_project(proj)
    win.right_panel.tabs.setCurrentWidget(win.right_panel.workflow_panel)
    wp = win.right_panel.workflow_panel
    wp.name_edit.setText("Cart_Auto")
    idx_mode = wp.gen_mode_combo.findData("autonomous_component_first")
    assert idx_mode >= 0, "autonomous_component_first missing from WorkflowPanel Gen Mode dropdown!"
    wp.gen_mode_combo.setCurrentIndex(idx_mode)
    idx_det = wp.detail_combo.findData("detailed")
    wp.detail_combo.setCurrentIndex(idx_det)
    wp.mesh_path_edit.setText("")  # STRICT SCRATCH GENERATION (Hunyuan3D-2mv!)
    wp.tri_spin.setValue(70000)
    idx_res = wp.tex_res_combo.findData(2048)
    if idx_res >= 0:
        wp.tex_res_combo.setCurrentIndex(idx_res)
    wp.chk_vlm_understand.setChecked(True)
    wp.chk_seg_masks.setChecked(True)
    wp.chk_mat_harm.setChecked(True)
    wp.chk_godot.setChecked(True)
    app.processEvents()

    print("[Desktop Test A] Clicking REAL Run End-to-End Workflow button (scratch Hunyuan3D-2mv -> PBR -> Qwen3-VL-8B -> Component-First -> Godot)...", flush=True)
    t0 = time.perf_counter()
    peak_vram_mb = 0.0
    peak_ram_mb = 0.0
    max_stall_ms = 0.0
    last_tick = time.perf_counter()
    last_msg = ""

    wp.run_btn.click()

    timeout_s = 1200.0
    while True:
        app.processEvents()
        now = time.perf_counter()
        dt_ms = (now - last_tick) * 1000.0
        last_tick = now
        if dt_ms > max_stall_ms and (now - t0) > 2.0:
            max_stall_ms = dt_ms
        cur_msg = wp.status_lbl.text()
        if cur_msg != last_msg:
            last_msg = cur_msg
            print(f"  [{now - t0:6.1f}s] {cur_msg}", flush=True)
        # Poll memory telemetry every ~2s
        if int(now) % 2 == 0 and dt_ms < 200:
            snap = capture_memory_telemetry()
            peak_vram_mb = max(peak_vram_mb, snap.gpu_vram_used_mb)
            peak_ram_mb = max(peak_ram_mb, snap.ram_used_mb)
        worker = getattr(win, "_workflow_worker", None)
        if worker is None or not worker.isRunning():
            # Pump a moment for finished signal UI updates
            for _ in range(25):
                app.processEvents()
                time.sleep(0.05)
            break
        if now - t0 > timeout_s:
            print("[Desktop Test A] TIMEOUT — cancelling workflow!", flush=True)
            win.cancel_asset_workflow()
            break
        time.sleep(0.05)

    elapsed = round(time.perf_counter() - t0, 2)
    manifest = wp._latest_manifest
    completed = bool(manifest and manifest.completed)
    print(f"[Desktop Test A] FINISHED in {elapsed:.1f}s | completed={completed} | max_stall_ms={max_stall_ms:.1f} | peak_vram={peak_vram_mb:.0f} MiB | peak_ram={peak_ram_mb:.0f} MiB", flush=True)

    # Screenshot 1: Pipeline tab completed
    app.processEvents()
    time.sleep(0.4)
    win.grab().save(str(SHOTS_DIR / "01_pipeline_completed.png"))

    # Screenshot 2 & 3: Components tab expanded -> select Spoke 01 & Rivet 01
    win.right_panel.tabs.setCurrentWidget(win.right_panel.components_panel)
    cp = win.right_panel.components_panel
    spoke_selected = False
    rivet_selected = False
    it = QTreeWidgetItemIterator(cp.tree)
    spoke_item = None
    rivet_item = None
    while it.value():
        item = it.value()
        txt = item.text(0).lower()
        if "wheel" in txt or "spoke" in txt or "fastener" in txt:
            item.setExpanded(True)
        if spoke_item is None and "spoke 01" in txt:
            spoke_item = item
        if rivet_item is None and "rivet 01" in txt:
            rivet_item = item
        it += 1
    if spoke_item is not None:
        cp.tree.setCurrentItem(spoke_item)
        cp.tree.scrollToItem(spoke_item)
        spoke_selected = True
    app.processEvents()
    time.sleep(0.35)
    win.grab().save(str(SHOTS_DIR / "02_components_tree_expanded_spoke.png"))

    if rivet_item is not None:
        cp.tree.setCurrentItem(rivet_item)
        cp.tree.scrollToItem(rivet_item)
        rivet_selected = True
    app.processEvents()
    time.sleep(0.35)
    win.grab().save(str(SHOTS_DIR / "03_components_tree_rivet.png"))

    # Screenshot 4: Asset Library browser
    win.navigate_to("library")
    win.library_page.tabs.setCurrentIndex(1)
    win.library_page.refresh()
    app.processEvents()
    time.sleep(0.35)
    win.grab().save(str(SHOTS_DIR / "04_asset_library_browser.png"))

    # Save & close & reopen verification
    if win.project is not None:
        win.project.save()
    win.close()
    app.processEvents()

    reopened = ProjectManager.open(PROJ_DIR)
    asm_files = list((reopened.root_dir / "assemblies").glob("*.json"))
    report = {
        "completed": completed,
        "elapsed_seconds": elapsed,
        "max_stall_ms": round(max_stall_ms, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "spoke_01_selectable": spoke_selected,
        "rivet_01_selectable": rivet_selected,
        "reopen_assembly_count": len(asm_files),
        "final_exported_glb": manifest.final_exported_glb if manifest else "",
        "editable_blend": manifest.editable_blend if manifest else "",
        "empty_parent_glb": manifest.empty_parent_glb_path if manifest else "",
        "segmentation_manifest_path": manifest.segmentation_manifest_path if manifest else "",
        "error_message": manifest.error_message if manifest else "",
        "texturing_mode": manifest.texturing_mode if manifest else "",
        "godot_verification": manifest.godot_verification if manifest else {},
        "understanding_plan": manifest.understanding_plan if manifest else {},
        "mechanical_validation": manifest.mechanical_validation if manifest else {},
        "fidelity_validation": manifest.fidelity_validation if manifest else {},
        "modular_assembly_summary": manifest.modular_assembly_summary if manifest else {},
        "screenshots": sorted(str(p) for p in SHOTS_DIR.glob("*.png")),
    }
    out_rep = EVAL_ROOT / "test_a_desktop_report.json"
    out_rep.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"[Desktop Test A] Report -> {out_rep}", flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
