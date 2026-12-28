"""End-to-end Forge3D desktop workflow & UI smoke tests (Pipeline tab + Regional/State Refs)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from forge3d.blender.detector import detect_blender_installations
from forge3d.core.models import AssetCategory
from forge3d.pipeline.asset_workflow import AssetWorkflowConfig, AssetWorkflowRunner
from forge3d.project.manager import ProjectManager
from forge3d.references.functional_refs import import_functional_reference


@pytest.mark.ui
def test_mainwindow_pipeline_tab_and_functional_ref_drawer(qtbot, tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from forge3d.ui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    # Verify Pipeline tab exists and exposes genuine controls
    rp = win.right_panel
    tab_names = [rp.tabs.tabText(i) for i in range(rp.tabs.count())]
    assert "Pipeline" in tab_names
    assert rp.workflow_panel.run_btn.isEnabled()

    # Create temp project, add functional ref, verify drawer updates
    proj = ProjectManager.create(tmp_path / "ui_wf_proj", name="UiWfProj", asset_category=AssetCategory.CREATURE)
    win.project = proj
    win.left_panel.set_project(proj)
    rp.set_project(proj)

    img_p = tmp_path / "eye_closeup.png"
    Image.new("RGBA", (64, 64), (240, 140, 30, 255)).save(str(img_p))
    import_functional_reference(proj, img_p, region_tag="head", state_tag="eye_closeup")
    win.left_panel.refresh_functional_references()
    assert win.left_panel.func_list.count() == 1
    assert "Added: 1" in win.left_panel.func_cov_lbl.text()

    # Non-biological category disables biological anatomy checkboxes honestly
    wp = rp.workflow_panel
    idx_prop = wp.cat_combo.findData(AssetCategory.PROP)
    wp.cat_combo.setCurrentIndex(idx_prop)
    assert not wp.chk_facial.isEnabled()
    assert not wp.chk_extremities.isEnabled()
    win.close()


@pytest.mark.blender
def test_e2e_asset_workflow_runner_on_disposable_prop(tmp_path: Path) -> None:
    installs = detect_blender_installations()
    if not installs:
        pytest.skip("Blender 5.2 not available")

    from forge3d.blender.bridge import BlenderBridge
    from forge3d.core.models import BlenderMode
    from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE

    # Build a small disposable prop GLB
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    src_glb = tmp_path / "prop_in.glb"
    try:
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("create_primitive", {"kind": "uv_sphere", "name": "Orb", "size": 0.6})
        bridge.execute_tool("export_glb", {"path": str(src_glb), "export_normals": False})
    finally:
        if hasattr(bridge, "process_manager"):
            bridge.process_manager.stop()

    proj = ProjectManager.create(tmp_path / "wf_prop_proj", name="WfProp", asset_category=AssetCategory.PROP)
    runner = AssetWorkflowRunner(
        blender_exe=Path(installs[0].executable),
        godot_exe=GODOT_DEFAULT_EXE if GODOT_DEFAULT_EXE.exists() else None,
    )
    cfg = AssetWorkflowConfig(
        asset_name="OrbProp",
        asset_category=AssetCategory.PROP,
        reuse_existing_mesh_path=str(src_glb),
        target_triangles=2000,
        enable_safe_repair=True,
        enable_optimize_and_uv=True,
        enable_facial_anatomy=True,  # Must safely bypass on PROP!
        enable_extremities=True,     # Must safely bypass on PROP!
        enable_bake_and_texture=True,
        enable_godot_verify=GODOT_DEFAULT_EXE.exists(),
    )
    manifest = runner.run(proj, cfg)
    assert manifest.completed is True
    assert Path(manifest.final_exported_glb).exists()
    assert manifest.triangle_accounting["total_triangles"] > 0
    smap = manifest.stage_map()
    assert smap["safe_repair"].status == "done"
    assert smap["optimize_uv"].status == "done"
    assert smap["export"].status == "done"
    if GODOT_DEFAULT_EXE.exists():
        assert smap["godot_verify"].status == "done"
        assert manifest.godot_verification.get("godot_engine_import_ok") is True

    # Resume test: re-running completed manifest is an instant idempotent no-op
    manifest2 = runner.run(proj, cfg, resume_manifest=manifest)
    assert manifest2.completed is True
    assert manifest2.final_exported_glb == manifest.final_exported_glb


@pytest.mark.ui
def test_run_workflow_button_executes_through_mainwindow_ui(qtbot, tmp_path: Path, monkeypatch) -> None:
    """Clicking the real Run End-to-End Workflow button must launch off-thread with zero NameError."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from forge3d.ui.main_window import MainWindow

    # Create a tiny valid disposable GLB without needing Blender or GPU
    import trimesh

    src_glb = tmp_path / "dummy_prop.glb"
    trimesh.creation.icosphere(subdivisions=1, radius=0.5).export(str(src_glb))

    win = MainWindow()
    qtbot.addWidget(win)
    proj = ProjectManager.create(tmp_path / "ui_click_proj", name="UiClickProj", asset_category=AssetCategory.PROP)
    win.project = proj
    win.left_panel.set_project(proj)
    win.right_panel.set_project(proj)

    wp = win.right_panel.workflow_panel
    wp.name_edit.setText("ClickTestProp")
    wp.mesh_path_edit.setText(str(src_glb))
    wp.chk_repair.setChecked(False)
    wp.chk_optimize.setChecked(False)
    wp.chk_facial.setChecked(False)
    wp.chk_extremities.setChecked(False)
    wp.chk_bake.setChecked(False)
    wp.chk_godot.setChecked(False)

    # Switch to Pipeline tab and click the actual button
    win.right_panel.tabs.setCurrentWidget(wp)
    qtbot.mouseClick(wp.run_btn, Qt.MouseButton.LeftButton)

    qtbot.waitUntil(lambda: wp.run_btn.isEnabled() and wp._latest_manifest is not None and wp._latest_manifest.completed, timeout=15000)
    manifest = wp._latest_manifest
    assert manifest is not None and manifest.completed is True
    assert manifest.final_exported_glb and Path(manifest.final_exported_glb).exists()
    assert wp.progress.value() == 100
    assert wp.stage_list.count() >= 8
    # Verify synchronized main-app progress, ControlBar pill, Jobs & History, and Checkpoints
    assert win.control_bar.job_pill.text() == "Completed"
    assert win.bottom_panel.progress.value() == 100
    assert "Workflow completed" in win.bottom_panel.job_label.text()
    assert win.bottom_panel.chk_table.rowCount() >= 1
    assert win.bottom_panel.ops_table.rowCount() >= 1
    win.close()


def test_stage2_reference_generation_presets_and_preprocessor_wiring(tmp_path: Path, monkeypatch) -> None:
    """Guard Stage 2 QUALITY_PRESETS dict unpacking, preprocessor signature, VRAM & event_cb wiring."""
    import trimesh
    from forge3d.core.models import ReferenceSlotType
    from forge3d.hardware.gpu_manager import GpuResourceManager
    from forge3d.models.catalog import get_model_entry
    from forge3d.references.processor import import_reference_file

    proj = ProjectManager.create(tmp_path / "stage2_ref_proj", name="Stage2RefProj", asset_category=AssetCategory.PROP)
    ref_png = tmp_path / "front_ref.png"
    img = Image.new("RGBA", (128, 128), (255, 255, 255, 255))
    for y in range(28, 100):
        for x in range(28, 100):
            img.putpixel((x, y), (90, 95, 110, 255))
    img.save(str(ref_png))
    import_reference_file(proj, ReferenceSlotType.FRONT, ref_png)

    real_entry = get_model_entry("hunyuan3d-2mv")
    assert real_entry is not None
    fake_entry = real_entry.model_copy(update={"installed": True})

    from forge3d.models import manager as mgr_mod

    monkeypatch.setattr(mgr_mod.ModelManagerService, "list_models", lambda self, gpu_vram_gb=16.0: [fake_entry])

    events: list[str] = []

    class _StubBackend:
        backend_id = "stub_hy3d"

        def __init__(self) -> None:
            self.loaded = False
            self.unloaded = False
            self.params_seen = None
            self.bundle_seen = None

        def load_model(self, entry, models_dir, low_vram_offload=False):
            self.loaded = True
            return {"vram_allocated_mb": 1024.0}

        def generate_candidate(self, entry, references, params, seed, output_glb_path, event_cb=None):
            self.bundle_seen = references
            self.params_seen = params
            if event_cb:
                event_cb({"stage": "inference", "step": 1, "total": 2})
                event_cb({"stage": "inference", "step": 2, "total": 2})
            trimesh.creation.box().export(str(output_glb_path))
            return {"ok": True}

        def unload_model(self):
            self.unloaded = True
            return {"unloaded": True}

        def request_cancel(self):
            pass

    stub = _StubBackend()
    gm = GpuResourceManager(reserve_mb=512.0, budget_mb=16384.0)
    runner = AssetWorkflowRunner(
        gpu_manager=gm,
        models_dir=tmp_path / "models",
        ai_backend=stub,
    )
    cfg = AssetWorkflowConfig(
        asset_name="StubProp",
        asset_category=AssetCategory.PROP,
        enable_safe_repair=False,
        enable_optimize_and_uv=False,
        enable_bake_and_texture=False,
        enable_godot_verify=False,
    )
    manifest = runner.run(proj, cfg, progress_cb=lambda _m, msg, _f: events.append(msg))
    assert manifest.completed is True
    assert stub.loaded is True
    assert stub.unloaded is True
    assert stub.params_seen is not None
    assert stub.params_seen.num_inference_steps == 30
    assert stub.params_seen.octree_resolution == 380
    assert stub.bundle_seen is not None and "front" in stub.bundle_seen.used_views
    assert any("step 1/2" in e for e in events)
    assert manifest.stage_map()["base_geometry"].status == "done"
    assert Path(manifest.final_exported_glb).exists()


def test_create_project_godot_preview_imports_cleanly(tmp_path: Path) -> None:
    import trimesh
    from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE
    from forge3d.pipeline.asset_workflow import create_project_godot_preview

    if not GODOT_DEFAULT_EXE.exists():
        pytest.skip("Godot 4.7.2 not available")

    glb_p = tmp_path / "preview_box.glb"
    trimesh.creation.box().export(str(glb_p))
    res = create_project_godot_preview(glb_p, tmp_path / "gd_prev", GODOT_DEFAULT_EXE, launch=False)
    assert res["imported"] is True
    assert res["import_report"]["ok"] is True
    assert res["import_report"]["verify"]["meshes"] >= 1
    assert res["import_report"]["errors"] == []


def test_windows_bat_launcher_check_only() -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    bat = repo_root / "launch_forge3d.bat"
    assert bat.exists()
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat), "-CheckOnly"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "Forge3D launcher OK" in proc.stdout
