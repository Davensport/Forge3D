"""D13 Acceptance Test C: D12 Regression Suite Verification.

Checks all previously working D12 capabilities without modifying any original project files:
  - Medieval Cart V3 exported GLB (D13 validation + Godot 4.7.2 headless import smoke)
  - Medieval Cart Wheel V1 exported GLB
  - Alchemy Workbench V1 exported GLB
  - Fantasy Sword Test V1 exported GLB
  - Anvil Test V2 exported GLB (compact_static_prop preserved intact!)
  - Existing ComponentLibrary entries (integrity & readability)
  - Pytest unit/E2E suite: test_autonomous_component_first, test_modular_unit, test_e2e_workflow_and_ui
Saves H:\\Forge3D\\Evaluation\\d13_production\\test_c_regression\\regression_report.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("FORGE3D_STRICT_OFFLINE", "1")
ROOT = Path(r"d:\Forge3D")
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = Path(r"H:\Forge3D\Evaluation\d13_production\test_c_regression")
GODOT_EXE = Path(r"C:\Users\Dylan\Desktop\Godot_v4.7.2-stable_win64_console.exe")

D12_ASSETS = [
    ("medieval_cart_v3", Path(r"H:\Forge3D\Projects\Medieval Cart V3\exports\Medieval_Cart_V3_wf_20261227_163716.glb")),
    ("medieval_cart_wheel_v1", Path(r"H:\Forge3D\Projects\Medieval Cart Wheel V1\exports\Medieval_Cart_Wheel_V1_wf_20261227_192157.glb")),
    ("alchemy_workbench_v1", Path(r"H:\Forge3D\Projects\Alchemy Workbench V1\exports\Alchemy_Workbench_V1_wf_20261227_172106.glb")),
    ("fantasy_sword_v1", Path(r"H:\Forge3D\Projects\Fantasy Sword Test V1\exports\Fantasy_Sword_Test_V1_wf_20261227_170503.glb")),
    ("anvil_test_v2", Path(r"H:\Forge3D\Projects\Anvil Test V2\exports\Anvil_Test_V2_wf_20261227_164818.glb")),
]
COMP_LIB_DIR = Path(r"H:\Forge3D\ComponentLibrary")


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke
    from forge3d.inspection.d13_validator import run_d13_asset_validation

    asset_reports: dict[str, dict] = {}
    for key, glb in D12_ASSETS:
        if not glb.exists():
            asset_reports[key] = {"exists": False, "error": f"Missing: {glb}"}
            continue
        val = run_d13_asset_validation(glb, expected_min_texture_res=1024)
        g_ok = None
        g_errs: list[str] = []
        if GODOT_EXE.exists():
            gv = run_godot_headless_import_smoke(glb, GODOT_EXE)
            g_ok = bool(gv.godot_engine_import_ok)
            g_errs = list(gv.godot_errors)
        asset_reports[key] = {
            "exists": True,
            "glb_path": str(glb),
            "size_mb": round(glb.stat().st_size / (1024 * 1024), 2),
            "technical_export_ok": val.technical_export_ok,
            "visual_quality_status": val.visual_quality_status,
            "functional_quality_status": val.functional_quality_status,
            "mesh_node_count": val.mesh_node_count,
            "unique_triangles": val.unique_triangles,
            "rendered_triangles": val.rendered_triangles,
            "material_count": val.material_count,
            "max_texture_res": val.max_texture_res,
            "geom_non_manifold_edges": val.geom_non_manifold_edges,
            "raw_non_manifold_edges": val.raw_non_manifold_edges,
            "defects": [d.model_dump(mode="json") for d in val.defects],
            "godot_import_ok": g_ok,
            "godot_errors": g_errs,
        }
        print(f"[TestC] {key:24s} export={val.technical_export_ok} vis={val.visual_quality_status:20s} nodes={val.mesh_node_count:2d} unique={val.unique_triangles:7d} tex={val.max_texture_res}px godot={g_ok}")

    # Verify ComponentLibrary integrity
    lib_entries = []
    if COMP_LIB_DIR.exists():
        for md in sorted(COMP_LIB_DIR.glob("*/metadata.json")):
            data = json.loads(md.read_text(encoding="utf-8"))
            glbs = list(md.parent.glob("*.glb"))
            lib_entries.append({
                "id": md.parent.name,
                "name": data.get("name", ""),
                "glb_exists": bool(glbs),
                "glb_size_bytes": glbs[0].stat().st_size if glbs else 0,
            })
    print(f"[TestC] ComponentLibrary entries: {len(lib_entries)} valid={sum(1 for e in lib_entries if e['glb_exists'])}")

    # Run targeted D12 pytest regression files
    py_exe = str(ROOT / ".venv" / "Scripts" / "python.exe")
    proc = subprocess.run(
        [
            py_exe, "-m", "pytest", "-q", "-m", "not blender and not ui",
            "tests/test_autonomous_component_first.py",
            "tests/test_modular_unit.py",
            "tests/test_e2e_workflow_and_ui.py",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    print(f"[TestC] Pytest rc={proc.returncode} :: {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''}")

    all_ok = (
        proc.returncode == 0
        and all(r.get("technical_export_ok") and r.get("godot_import_ok") is not False for r in asset_reports.values())
        and all(e["glb_exists"] for e in lib_entries)
    )
    rep = {
        "ok": all_ok,
        "assets": asset_reports,
        "component_library": lib_entries,
        "pytest_returncode": proc.returncode,
        "pytest_tail": proc.stdout.strip().splitlines()[-5:] if proc.stdout.strip() else [],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "regression_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
