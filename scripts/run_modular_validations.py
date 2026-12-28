"""Step 5C: Run universal modular reconstruction & validation on isolated copies of all 4 user baselines.

STRICTLY READ-ONLY on H:\\Forge3D\\Projects\\*! All outputs go to H:\\Forge3D\\Evaluation\\modular_v01\\.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, r"D:\Forge3D\src")

from forge3d.blender.bridge import BlenderBridge
from forge3d.components.library import ComponentLibraryManager
from forge3d.components.modular_reconstructor import run_modular_reconstruction
from forge3d.components.schemas import ArticulationSpec, LibraryComponentMetadata
from forge3d.components.spatial_validator import validate_modular_assembly
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.evaluation.godot_showcase import GODOT_DEFAULT_EXE
from forge3d.hardware.memory_telemetry import capture_memory_telemetry
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.godot_smoke import run_godot_headless_import_smoke

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
EVAL_ROOT = Path(r"H:\Forge3D\Evaluation\modular_v01\derived_outputs")
LIB_REUSE_DIR = Path(r"H:\Forge3D\Evaluation\modular_v01\library_reuse")
PROJECTS_ROOT = Path(r"H:\Forge3D\Projects")


def _load_refs(project_name: str) -> dict[str, Path]:
    proot = PROJECTS_ROOT / project_name
    pj = json.loads((proot / "project.json").read_text(encoding="utf-8"))
    refs: dict[str, Path] = {}
    for r in pj.get("references", []):
        rel = r.get("processed_rel_path") or r.get("original_rel_path")
        if rel and (proot / rel).exists():
            refs[r["slot"].lower()] = (proot / rel).resolve()
    return refs


def _godot_check(glb_path: str | Path) -> dict[str, Any]:
    if not GODOT_DEFAULT_EXE.exists():
        return {"skipped": True}
    gs = run_godot_headless_import_smoke(glb_path, GODOT_DEFAULT_EXE)
    return gs.model_dump(mode="json")


def main() -> None:
    t_all = time.perf_counter()
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    LIB_REUSE_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "assets": {}, "memory_start": capture_memory_telemetry().to_dict()}

    br = BlenderBridge()
    try:
        br.launch_and_connect(BLENDER_EXE, BlenderMode.BACKGROUND)

        # ------------------------------------------------------------------
        # 1. Medieval Cart V3 (Primary Validation + Component Library Reuse!)
        # ------------------------------------------------------------------
        print("=== [1/4] Medieval Cart V3 Modular ===")
        cart_src = PROJECTS_ROOT / "Medieval Cart V3" / "exports" / "Medieval_Cart_V3_wf_20261227_163716.glb"
        cart_dir = EVAL_ROOT / "medieval_cart_v3"
        cart_res = run_modular_reconstruction(
            br,
            cart_src,
            cart_dir,
            asset_name="Medieval_Cart_V3",
            asset_category=AssetCategory.PROP,
            generation_mode="hybrid",
            target_triangles=40000,
            reference_paths=_load_refs("Medieval Cart V3"),
        )
        # Exploded & rotated pose GLBs for inspection sheets
        cart_exp_glb = cart_dir / "Medieval_Cart_V3_exploded.glb"
        br.execute_tool(
            "export_exploded_or_posed_preview",
            {"input_glb_path": cart_res["modular_glb_path"], "output_glb_path": str(cart_exp_glb), "explode_factor": 0.90},
        )
        cart_res["exploded_glb_path"] = str(cart_exp_glb)
        cart_res["godot_import"] = _godot_check(cart_res["modular_glb_path"])
        results["assets"]["medieval_cart_v3"] = cart_res
        print(f"  Cart OK={cart_res['ok']} archetype={cart_res['detected_archetype']} tris={cart_res['spatial_validation']['total_triangles']:,} inst={cart_res['spatial_validation']['instanced_mesh_count']} mats={cart_res['spatial_validation']['material_count']} godot_ok={cart_res['godot_import'].get('godot_engine_import_ok')}")

        # Save reconstructed spoked wheel into H:\Forge3D\ComponentLibrary & reuse in secondary assembly (ZERO AI!)
        wheel_src = Path(cart_res["blender_report"]["wheel_standalone_glb"])
        lib = ComponentLibraryManager()
        # Reuse existing ID slot cleanly by checking name or saving fresh versioned entry
        wheel_meta = lib.save_component(
            wheel_src,
            LibraryComponentMetadata(
                entry_id="medieval_cart_spoked_wheel_v1",
                name="Medieval Cart 8-Spoke Wheel",
                category=AssetCategory.VEHICLE_MECHANICAL.value,
                role_tag="wheel",
                provenance="procedural_generated",
                triangle_count=int(cart_res["spatial_validation"]["total_triangles"] // 4),
                materials=["Mat_Cart_Wood", "Mat_Cart_Iron"],
                compatible_relationships=["rotational_axle", "removable", "symmetrical_counterpart"],
                articulation=ArticulationSpec(
                    articulation_type="rotational_axle",
                    axis_blender=[1.0, 0.0, 0.0],
                    wheel_radius=float(cart_res["blender_report"]["wheel_radius"]),
                    continuous_rotation=True,
                    physics_detachable=True,
                ),
                generation_params={"spoke_count": cart_res["blender_report"]["spoke_count"], "radius": cart_res["blender_report"]["wheel_radius"]},
                notes="Extracted & saved from Medieval Cart V3 modular reconstruction; reused in secondary hand-truck with zero AI generation.",
            ),
        )
        wheel_sha_before = compute_file_sha256(lib.resolve_mesh_path(wheel_meta.entry_id))
        sec_glb = LIB_REUSE_DIR / "Secondary_HandTruck_Modular.glb"
        sec_blend = LIB_REUSE_DIR / "Secondary_HandTruck_Modular.blend"
        sec_exp_glb = LIB_REUSE_DIR / "Secondary_HandTruck_Exploded.glb"
        sec_res = br.execute_tool(
            "build_reused_wheel_secondary_assembly",
            {
                "wheel_glb_path": str(lib.resolve_mesh_path(wheel_meta.entry_id)),
                "output_glb_path": str(sec_glb),
                "output_blend_path": str(sec_blend),
                "asset_name": "Secondary_HandTruck",
                "wheel_scale": 0.85,
            },
        )
        br.execute_tool(
            "export_exploded_or_posed_preview",
            {"input_glb_path": str(sec_glb), "output_glb_path": str(sec_exp_glb), "explode_factor": 0.78},
        )
        wheel_sha_after = compute_file_sha256(lib.resolve_mesh_path(wheel_meta.entry_id))
        sec_val = validate_modular_assembly(sec_glb)
        results["library_reuse"] = {
            "library_entry_id": wheel_meta.entry_id,
            "library_root": str(lib.root),
            "library_wheel_sha256_before": wheel_sha_before,
            "library_wheel_sha256_after": wheel_sha_after,
            "library_wheel_immutable_ok": wheel_sha_before == wheel_sha_after,
            "blender_report": sec_res,
            "exploded_glb_path": str(sec_exp_glb),
            "spatial_validation": sec_val,
            "godot_import": _godot_check(sec_glb),
        }
        print(f"  Library reuse OK={sec_val['ok']} immutable={wheel_sha_before == wheel_sha_after} godot_ok={results['library_reuse']['godot_import'].get('godot_engine_import_ok')}")

        # ------------------------------------------------------------------
        # 2. Alchemy Workbench V1 (Secondary Validation)
        # ------------------------------------------------------------------
        print("=== [2/4] Alchemy Workbench V1 Modular ===")
        wb_src = PROJECTS_ROOT / "Alchemy Workbench V1" / "exports" / "Alchemy_Workbench_V1_wf_20261227_172106.glb"
        wb_dir = EVAL_ROOT / "alchemy_workbench_v1"
        wb_res = run_modular_reconstruction(
            br,
            wb_src,
            wb_dir,
            asset_name="Alchemy_Workbench_V1",
            asset_category=AssetCategory.FURNITURE_PROP,
            generation_mode="hybrid",
            target_triangles=60000,
            reference_paths=_load_refs("Alchemy Workbench V1"),
        )
        wb_exp = wb_dir / "Alchemy_Workbench_V1_exploded.glb"
        wb_open = wb_dir / "Alchemy_Workbench_V1_drawers_open.glb"
        br.execute_tool("export_exploded_or_posed_preview", {"input_glb_path": wb_res["modular_glb_path"], "output_glb_path": str(wb_exp), "explode_factor": 0.72})
        br.execute_tool("export_exploded_or_posed_preview", {"input_glb_path": wb_res["modular_glb_path"], "output_glb_path": str(wb_open), "explode_factor": 0.0, "articulation_value": 0.85})
        wb_res["exploded_glb_path"] = str(wb_exp)
        wb_res["drawers_open_glb_path"] = str(wb_open)
        wb_res["godot_import"] = _godot_check(wb_res["modular_glb_path"])
        results["assets"]["alchemy_workbench_v1"] = wb_res
        print(f"  Workbench OK={wb_res['ok']} parts={wb_res['spatial_validation']['mesh_node_count']} mats={wb_res['spatial_validation']['material_count']} godot_ok={wb_res['godot_import'].get('godot_engine_import_ok')}")

        # ------------------------------------------------------------------
        # 3. Fantasy Sword V1 (Secondary Validation + Ruby Gem Swap Variant)
        # ------------------------------------------------------------------
        print("=== [3/4] Fantasy Sword V1 Modular ===")
        sw_src = PROJECTS_ROOT / "Fantasy Sword Test V1" / "exports" / "Fantasy_Sword_Test_V1_wf_20261227_170503.glb"
        sw_dir = EVAL_ROOT / "fantasy_sword_v1"
        sw_res = run_modular_reconstruction(
            br,
            sw_src,
            sw_dir,
            asset_name="Fantasy_Sword_V1",
            asset_category=AssetCategory.WEAPON_EQUIPMENT,
            generation_mode="hybrid",
            target_triangles=20000,
            reference_paths=_load_refs("Fantasy Sword Test V1"),
        )
        sw_exp = sw_dir / "Fantasy_Sword_V1_exploded.glb"
        br.execute_tool("export_exploded_or_posed_preview", {"input_glb_path": sw_res["modular_glb_path"], "output_glb_path": str(sw_exp), "explode_factor": 0.90})
        # Independent Ruby gemstone variant (zero AI pass!)
        ruby_cands = json.loads((sw_dir / "component_detection_report.json").read_text(encoding="utf-8"))["candidates"]
        for c in ruby_cands:
            if "gem_rgb" in (c.get("extra_params") or {}):
                c["extra_params"]["gem_rgb"] = [0.88, 0.10, 0.18]
        sw_ruby_glb = sw_dir / "Fantasy_Sword_V1_ruby_variant.glb"
        br.execute_tool(
            "reconstruct_weapon_assembly",
            {
                "source_glb_path": str(sw_src),
                "output_glb_path": str(sw_ruby_glb),
                "asset_name": "Fantasy_Sword_V1",
                "candidates": ruby_cands,
                "texture_library_dir": str(sw_dir / "shared_textures"),
            },
        )
        sw_res["exploded_glb_path"] = str(sw_exp)
        sw_res["ruby_variant_glb_path"] = str(sw_ruby_glb)
        sw_res["godot_import"] = _godot_check(sw_res["modular_glb_path"])
        results["assets"]["fantasy_sword_v1"] = sw_res
        print(f"  Sword OK={sw_res['ok']} parts={sw_res['spatial_validation']['mesh_node_count']} sockets={sw_res['spatial_validation']['socket_names']} godot_ok={sw_res['godot_import'].get('godot_engine_import_ok')}")

        # ------------------------------------------------------------------
        # 4. Anvil V2 Regression (Hybrid -> recommends Standard; optional Modular 2-part)
        # ------------------------------------------------------------------
        print("=== [4/4] Anvil V2 Regression ===")
        av_src = PROJECTS_ROOT / "Anvil Test V2" / "exports" / "Anvil_Test_V2_wf_20261227_164818.glb"
        av_dir = EVAL_ROOT / "anvil_v2"
        av_hyb = run_modular_reconstruction(
            br,
            av_src,
            av_dir / "hybrid_check",
            asset_name="Anvil_V2",
            asset_category=AssetCategory.PROP,
            generation_mode="hybrid",
            target_triangles=60000,
            reference_paths=_load_refs("Anvil Test V2"),
        )
        av_mod = run_modular_reconstruction(
            br,
            av_src,
            av_dir / "modular_2part",
            asset_name="Anvil_V2",
            asset_category=AssetCategory.PROP,
            generation_mode="modular",
            target_triangles=60000,
            reference_paths=_load_refs("Anvil Test V2"),
            force_stacked_split=True,
        )
        av_exp = av_dir / "modular_2part" / "Anvil_V2_exploded.glb"
        br.execute_tool("export_exploded_or_posed_preview", {"input_glb_path": av_mod["modular_glb_path"], "output_glb_path": str(av_exp), "explode_factor": 0.65})
        av_mod["exploded_glb_path"] = str(av_exp)
        av_mod["godot_import"] = _godot_check(av_mod["modular_glb_path"])
        results["assets"]["anvil_v2"] = {"hybrid_check": av_hyb, "modular_2part": av_mod}
        print(f"  Anvil hybrid_skipped={av_hyb.get('skipped_modular')} mod_ok={av_mod['ok']} parts={av_mod['spatial_validation']['mesh_node_count']}")
    finally:
        br.disconnect(graceful=True)

    results["memory_end"] = capture_memory_telemetry().to_dict()
    results["total_elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    out_json = EVAL_ROOT / "modular_validations_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"ALL DONE in {results['total_elapsed_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
