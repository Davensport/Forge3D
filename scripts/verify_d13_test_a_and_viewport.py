"""D13 Test A & Phase 8 Real-GPU Desktop Viewport Verification.

Opens the safe copy of Test_U02 (`H:\\Forge3D\\Evaluation\\d13_production\\test_u02_copy`)
inside a real visible Forge3D MainWindow (RTX 4070 Ti SUPER OpenGL 3.3 Core context) and:
  1. Verifies PBR textured rendering (base_color + normal + ORM uploaded, non-white pixels)
  2. Verifies true component isolation for Base Support & Upper Body (stats + framebuffer diff)
  3. Verifies Explode 50%, Wireframe, Solid, Normals, Pivots overlays & zero GL errors
  4. Saves real desktop screenshots and JSON report under test_a_viewport/
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from forge3d.app import configure_gl_surface_format
from forge3d.config.settings import AppSettings
from forge3d.project.manager import ProjectManager
from forge3d.ui.main_window import MainWindow
from forge3d.ui.theme import apply_theme


def _grab_vp_rgb(vp) -> np.ndarray:
    img = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=w * h * 4).reshape((h, w, 4))[:, :, :3].copy()
    return arr


def _pixel_diff_pct(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 100.0
    diff = np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=2)
    return round(100.0 * float(np.mean(diff > 10)), 2)


def _fg_saturation_mean(rgb: np.ndarray) -> float:
    # Exclude dark studio background pixels
    mx = np.max(rgb, axis=2).astype(np.float32)
    mn = np.min(rgb, axis=2).astype(np.float32)
    fg = mx > 45.0
    if not np.any(fg):
        return 0.0
    sat = (mx[fg] - mn[fg]) / np.maximum(mx[fg], 1.0)
    return round(float(np.mean(sat)), 4)


def main() -> int:
    copy_proj_dir = Path(r"H:\Forge3D\Evaluation\d13_production\test_u02_copy")
    out_dir = Path(r"H:\Forge3D\Evaluation\d13_production\test_a_viewport")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep user settings.json clean and suppress modal recovery prompt
    tmp_cfg = tempfile.mkdtemp(prefix="forge3d_d13_cfg_")
    os.environ["FORGE3D_CONFIG_DIR"] = tmp_cfg
    QMessageBox.question = staticmethod(lambda *a, **kw: QMessageBox.StandardButton.No)  # type: ignore[assignment]

    configure_gl_surface_format()
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)

    settings = AppSettings(
        default_projects_dir=str(copy_proj_dir.parent),
        models_dir=r"H:\Forge3D\Models",
    )
    win = MainWindow(settings=settings, start_monitor=False)
    win.resize(1600, 960)
    win.show()

    def _pump(rounds: int = 8) -> None:
        for _ in range(rounds):
            win.viewport_panel.viewport.repaint()
            app.processEvents()
            time.sleep(0.02)

    try:
        proj = ProjectManager.open(copy_proj_dir)
        win._set_active_project(proj)
        # Switch right panel to Components tab
        rp = win.right_panel
        for i in range(rp.tabs.count()):
            if "part" in rp.tabs.tabText(i).lower() or "comp" in rp.tabs.tabText(i).lower():
                rp.tabs.setCurrentIndex(i)
                break

        vp = win.viewport_panel.viewport
        glb_path = proj.root_dir / proj.metadata.active_model_rel_path
        # Wait for any async loader started by _set_active_project to settle first
        vp.shutdown_async_loaders(timeout_ms=5000)
        app.processEvents()
        win._on_component_show_all()
        vp.load_model(glb_path, frame_camera=True)
        vp.set_shading_mode("material")
        vp.set_lighting_preset("neutral_studio")
        vp.set_view_preset("front")
        _pump(10)

        gl_info = {
            "vendor": vp.gl_vendor,
            "renderer": vp.gl_renderer,
            "version": vp.gl_version,
            "gl_ready": vp.gl_ready,
            "last_gl_error": vp.last_gl_error,
        }
        assert vp.gl_ready, "OpenGL context not ready"
        assert vp.last_gl_error == 0, f"GL error after load: {vp.last_gl_error}"

        gpu_tex_info = [
            {
                "name": sm.name,
                "verts": sm.raw_vertex_count,
                "tris": sm.face_count,
                "has_base_tex": bool(sm.tex_base),
                "has_normal_tex": bool(sm.tex_normal),
                "has_orm_tex": bool(sm.tex_orm),
                "has_ao": sm.has_ao,
                "has_mr": sm.has_mr,
            }
            for sm in (vp._gpu_model.submeshes if vp._gpu_model else [])
        ]

        # 1. Full textured PBR view (front & 3/4)
        stats_all = vp.visible_and_selected_stats()
        fb_all_front = _grab_vp_rgb(vp)
        sat_all = _fg_saturation_mean(fb_all_front)
        win.grab().save(str(out_dir / "test_a_01_full_textured_front.png"), "PNG")

        vp.set_view_preset("three_quarter")
        _pump(6)
        win.grab().save(str(out_dir / "test_a_01b_full_textured_3q.png"), "PNG")

        # 2. Solid vs Material check
        vp.set_view_preset("front")
        vp.set_shading_mode("solid")
        _pump(6)
        fb_solid = _grab_vp_rgb(vp)
        sat_solid = _fg_saturation_mean(fb_solid)
        diff_mat_vs_solid = _pixel_diff_pct(fb_all_front, fb_solid)
        win.grab().save(str(out_dir / "test_a_06_solid_mode.png"), "PNG")

        # Back to Material for isolation tests
        vp.set_shading_mode("material")
        _pump(6)

        # Find Base Support and Upper Body component IDs from assembly graph
        graph = win._assembly_graph
        assert graph is not None, "AssemblyGraph did not load"
        base_cid = next(cid for cid, n in graph.nodes.items() if "base" in n.name.lower())
        upper_cid = next(cid for cid, n in graph.nodes.items() if "upper" in n.name.lower())

        # 3. Isolate Base Support (keep front camera fixed for clean pixel diff)
        win._on_component_isolate(base_cid)
        vp.set_view_preset("front")
        vp.frame_model()
        _pump(8)
        stats_base = vp.visible_and_selected_stats()
        fb_base = _grab_vp_rgb(vp)
        diff_base_vs_all = _pixel_diff_pct(fb_all_front, fb_base)
        win.grab().save(str(out_dir / "test_a_02_isolated_base_support.png"), "PNG")
        assert vp.last_gl_error == 0

        # 4. Isolate Upper Body
        win._on_component_isolate(upper_cid)
        vp.set_view_preset("front")
        vp.frame_model()
        _pump(8)
        stats_upper = vp.visible_and_selected_stats()
        fb_upper = _grab_vp_rgb(vp)
        diff_upper_vs_all = _pixel_diff_pct(fb_all_front, fb_upper)
        diff_upper_vs_base = _pixel_diff_pct(fb_base, fb_upper)
        win.grab().save(str(out_dir / "test_a_03_isolated_upper_body.png"), "PNG")
        assert vp.last_gl_error == 0

        # 5. Show All + Explode 50% + Pivots
        win._on_component_show_all()
        vp.set_view_preset("three_quarter")
        vp.set_show_pivots(True)
        vp.set_explode_factor(0.5)
        _pump(8)
        win.grab().save(str(out_dir / "test_a_04_exploded_50pct.png"), "PNG")
        assert vp.last_gl_error == 0

        # 6. Wireframe mode
        vp.set_explode_factor(0.0)
        vp.set_show_pivots(False)
        vp.set_shading_mode("wireframe")
        _pump(8)
        win.grab().save(str(out_dir / "test_a_05_wireframe.png"), "PNG")
        assert vp.last_gl_error == 0

        # 7. Normals diagnostic mode
        vp.set_shading_mode("normals")
        _pump(6)
        win.grab().save(str(out_dir / "test_a_07_normals.png"), "PNG")
        assert vp.last_gl_error == 0

        report = {
            "gl_info": gl_info,
            "gpu_submeshes": gpu_tex_info,
            "stats_all": stats_all,
            "stats_isolated_base_support": stats_base,
            "stats_isolated_upper_body": stats_upper,
            "saturation_material_fg": sat_all,
            "saturation_solid_fg": sat_solid,
            "pixel_diff_material_vs_solid_pct": diff_mat_vs_solid,
            "pixel_diff_base_vs_all_pct": diff_base_vs_all,
            "pixel_diff_upper_vs_all_pct": diff_upper_vs_all,
            "pixel_diff_upper_vs_base_pct": diff_upper_vs_base,
            "checks": {
                "textures_uploaded": all(s["has_base_tex"] and s["has_normal_tex"] and s["has_orm_tex"] for s in gpu_tex_info),
                "textured_non_white": sat_all > 0.08 and diff_mat_vs_solid > 5.0,
                "base_isolation_stats_ok": stats_base["visible_tris"] == 33055 and stats_base["visible_parts"] == 1,
                "upper_isolation_stats_ok": stats_upper["visible_tris"] == 37395 and stats_upper["visible_parts"] == 1,
                "isolation_changes_rendered_pixels": diff_base_vs_all > 3.0 and diff_upper_vs_all > 3.0 and diff_upper_vs_base > 8.0,
                "zero_gl_errors": vp.last_gl_error == 0,
            },
        }
        (out_dir / "test_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        all_ok = all(report["checks"].values())
        return 0 if all_ok else 2
    finally:
        win.close()
        app.processEvents()


if __name__ == "__main__":
    raise SystemExit(main())
