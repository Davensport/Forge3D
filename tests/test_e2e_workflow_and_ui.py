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
