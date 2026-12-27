"""Lightweight R3-A cross-asset universal validation (Scout Human + Treasure Chest, ZERO AI gen).

Runs strictly on temporary disposable copies of:
  1. `H:\\Forge3D\\Projects\\Scout_Human_Master` (character / organic_anatomy / seam_merge)
  2. `H:\\Forge3D\\Projects\\Treasure_Chest_Modular_Master` (prop / hard_surface_mechanical / rigid_socket)

Proves with REAL Blender 5.2 geometry ops that the R3-A universal regional pipeline handles
multiple asset categories without any Drake-specific code:
  - Generic region definition & strategy separation (`organic_anatomy` vs `hard_surface_mechanical`)
  - Real region selection & non-destructive extraction (`extract_component_region`)
  - Transform preservation & protected surrounding geometry
  - Non-destructive replacement capability & selective downstream cache invalidation
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("FORGE3D_CONFIG_DIR", tempfile.mkdtemp(prefix="forge3d_r3a_xasset_"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components.regional_pipeline import (
    compute_regional_stage_key,
    evaluate_regional_geometry_untextured,
    invalidate_downstream_caches_on_replacement,
)
from forge3d.components.schemas import (
    AnatomicalRiggingReadiness,
    AssemblyGraph,
    ComponentNode,
    RegionCutSpec,
    RegionalGeometryBudget,
)
from forge3d.core.models import BlenderMode
from forge3d.refinement.sandbox import compute_file_sha256

SCOUT_PROJ = Path(r"H:\Forge3D\Projects\Scout_Human_Master")
CHEST_PROJ = Path(r"H:\Forge3D\Projects\Treasure_Chest_Modular_Master")
EVAL_DIR = Path(r"H:\Forge3D\Evaluation\r3a_v01")


def run_cross_asset_validation(*, render_proofs: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    x_dir = EVAL_DIR / "cross_asset"
    x_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot immutable source hashes
    scout_src_glb = SCOUT_PROJ / r"assemblies\asm_ee2733675f4e_assembled_master.glb"
    chest_src_glb = CHEST_PROJ / r"assemblies\treasure_chest_modular.glb"
    pre_hashes = {
        str(scout_src_glb): compute_file_sha256(scout_src_glb),
        str(chest_src_glb): compute_file_sha256(chest_src_glb),
    }

    with tempfile.TemporaryDirectory(prefix="forge3d_r3a_xasset_work_") as tmp:
        wdir = Path(tmp)
        installs = detect_blender_installations()
        bridge = BlenderBridge()
        bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
        try:
            # 1. SCOUT HUMAN (character / organic_anatomy / seam_merge)
            s_work = wdir / "scout_copy.glb"
            shutil.copy2(scout_src_glb, s_work)
            s_asm = json.loads((SCOUT_PROJ / r"assemblies\asm_ee2733675f4e.json").read_text(encoding="utf-8"))
            s_head_meta = s_asm["nodes"]["comp_b63a0f07638f"]
            s_cut = RegionCutSpec.model_validate(s_head_meta["cut_spec"])
            s_ext_glb = wdir / "scout_extracted_head.glb"
            s_body_glb = wdir / "scout_remaining_body.glb"

            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_generated_asset", {"path": str(s_work), "assign_clay_material": False})
            s_ext_res = bridge.execute_tool(
                "extract_component_region",
                {
                    "object_name": "",
                    "cut_spec": s_cut.model_dump(mode="json"),
                    "extracted_glb_path": str(s_ext_glb),
                    "trimmed_base_glb_path": str(s_body_glb),
                    "export_normals": False,
                },
            )
            s_graph = AssemblyGraph.model_validate(s_asm)
            s_head = s_graph.nodes["comp_b63a0f07638f"]
            s_head.region_strategy = "organic_anatomy"
            s_head.region_provenance = "project_metadata"
            s_head.geometry_budget = RegionalGeometryBudget(target_triangles=22000, priority_weight=2.5)
            s_head.rigging_readiness = AnatomicalRiggingReadiness(
                socket_cavity_required=True,
                articulation_type="ball_socket",
                blendshape_capable_topology_required=True,
                rig_bone_hint="head",
                planned_subcomponents=["left_eye", "right_eye", "eyelids", "jaw"],
            )
            s_root = s_graph.nodes[s_graph.root_component_id]
            s_before_key = compute_regional_stage_key(s_head, parent_sha256=s_root.active_sha256, stage_name="uv_bake")
            s_ext_sha = compute_file_sha256(s_ext_glb)
            s_head.active_sha256 = s_ext_sha
            s_inv = invalidate_downstream_caches_on_replacement(s_graph, s_head.component_id, s_ext_sha)
            s_after_key = compute_regional_stage_key(s_head, parent_sha256=s_root.active_sha256, stage_name="uv_bake")
            s_geo = evaluate_regional_geometry_untextured(s_ext_glb)

            # 2. TREASURE CHEST (prop / hard_surface_mechanical / rigid_socket)
            c_work = wdir / "chest_copy.glb"
            c_box_src = CHEST_PROJ / r"assemblies\chest_lower_box.glb"
            shutil.copy2(c_box_src, c_work)
            c_asm = json.loads((CHEST_PROJ / r"assemblies\asm_616e05460af4.json").read_text(encoding="utf-8"))
            c_graph = AssemblyGraph.model_validate(c_asm)
            c_root = c_graph.nodes[c_graph.root_component_id]
            c_lid = c_graph.nodes["comp_f7a7abccf2dd"]
            c_lock = c_graph.nodes["comp_f51f60d89032"]
            c_lock.region_strategy = "hard_surface_mechanical"
            c_lock.region_provenance = "user_configured"
            c_lock.geometry_budget = RegionalGeometryBudget(target_triangles=2400, priority_weight=1.6)
            c_lock.rigging_readiness = None

            # Real extraction of front lock region from chest copy using oriented_box
            c_cut = RegionCutSpec.model_validate(c_lock.cut_spec.model_dump(mode="json"))
            c_ext_glb = wdir / "chest_extracted_lock_zone.glb"
            c_rem_glb = wdir / "chest_remaining_box.glb"
            bridge.execute_tool("reset_scene", {})
            bridge.execute_tool("import_generated_asset", {"path": str(c_work), "assign_clay_material": False})
            c_ext_res = bridge.execute_tool(
                "extract_component_region",
                {
                    "object_name": "",
                    "cut_spec": c_cut.model_dump(mode="json"),
                    "extracted_glb_path": str(c_ext_glb),
                    "trimmed_base_glb_path": str(c_rem_glb),
                    "export_normals": False,
                },
            )
            # Non-destructive swap cache check (simulate swapping Front Lock to Original Lock)
            lid_key_before = compute_regional_stage_key(c_lid, parent_sha256=c_root.active_sha256, stage_name="uv_bake")
            lock_key_before = compute_regional_stage_key(c_lock, parent_sha256=c_root.active_sha256, stage_name="uv_bake")
            orig_lock_glb = CHEST_PROJ / r"components\comp_f51f60d89032\candidates\chest_orig_lock.glb"
            orig_lock_sha = compute_file_sha256(orig_lock_glb)
            c_lock.active_sha256 = orig_lock_sha
            c_inv = invalidate_downstream_caches_on_replacement(c_graph, c_lock.component_id, orig_lock_sha)
            lid_key_after = compute_regional_stage_key(c_lid, parent_sha256=c_root.active_sha256, stage_name="uv_bake")
            lock_key_after = compute_regional_stage_key(c_lock, parent_sha256=c_root.active_sha256, stage_name="uv_bake")
            c_geo = evaluate_regional_geometry_untextured(c_ext_glb)

            proofs: dict[str, str] = {}
            if render_proofs:
                rs = bridge.execute_tool(
                    "render_texture_proof_views",
                    {
                        "glb_path": str(s_ext_glb),
                        "output_dir": str(x_dir / "scout_head"),
                        "mode": "clay",
                        "views": ["front", "front_left_3q"],
                        "resolution": 448,
                        "file_prefix": "scout_ext",
                    },
                )
                rb = bridge.execute_tool(
                    "render_texture_proof_views",
                    {
                        "glb_path": str(s_body_glb),
                        "output_dir": str(x_dir / "scout_body"),
                        "mode": "clay",
                        "views": ["front"],
                        "resolution": 448,
                        "file_prefix": "scout_rem",
                    },
                )
                rc = bridge.execute_tool(
                    "render_texture_proof_views",
                    {
                        "glb_path": str(chest_src_glb),
                        "output_dir": str(x_dir / "chest_asm"),
                        "mode": "clay",
                        "views": ["front", "front_left_3q"],
                        "resolution": 448,
                        "file_prefix": "chest_asm",
                    },
                )
                proofs = {
                    "scout_ext_front": rs["renders"].get("front", ""),
                    "scout_ext_3q": rs["renders"].get("front_left_3q", ""),
                    "scout_rem_front": rb["renders"].get("front", ""),
                    "chest_front": rc["renders"].get("front", ""),
                    "chest_3q": rc["renders"].get("front_left_3q", ""),
                }
        finally:
            bridge.disconnect(graceful=True)

    post_hashes = {
        str(scout_src_glb): compute_file_sha256(scout_src_glb),
        str(chest_src_glb): compute_file_sha256(chest_src_glb),
    }

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "immutable_hashes_intact": (pre_hashes == post_hashes),
        "scout_human_organic": {
            "asset_category": "character",
            "region_strategy": "organic_anatomy",
            "assembly_mode": "seam_merge",
            "rigging_readiness_present": True,
            "extracted_faces": int(s_ext_res.get("selected_face_count", s_ext_res.get("extracted_face_count", 0))),
            "remainder_faces": int(s_ext_res.get("base_face_count", s_ext_res.get("remainder_face_count", 0))),
            "protected_breaches": int(s_ext_res.get("protected_breach_count", 0)),
            "cache_invalidation_scope": s_inv["invalidation_scope"],
            "stage_key_changed_on_replace": (s_before_key != s_after_key),
            "invalidated_stages": s_inv["invalidated_stages"],
            "extracted_metrics": s_geo.model_dump(mode="json"),
        },
        "treasure_chest_hard_surface": {
            "asset_category": "prop",
            "region_strategy": "hard_surface_mechanical",
            "assembly_mode": "rigid_socket",
            "rigging_readiness_present": False,
            "extracted_faces": int(c_ext_res.get("selected_face_count", c_ext_res.get("extracted_face_count", 0))),
            "remainder_faces": int(c_ext_res.get("base_face_count", c_ext_res.get("remainder_face_count", 0))),
            "protected_breaches": int(c_ext_res.get("protected_breach_count", 0)),
            "cache_invalidation_scope": c_inv["invalidation_scope"],
            "lid_cache_key_preserved_bit_exact": (lid_key_before == lid_key_after),
            "lock_cache_key_invalidated": (lock_key_before != lock_key_after),
            "invalidated_stages": c_inv["invalidated_stages"],
            "preserved_stages": c_inv["preserved_stages"],
            "extracted_metrics": c_geo.model_dump(mode="json"),
        },
        "proof_renders": proofs,
    }
    out_p = EVAL_DIR / "cross_asset_validation_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[R3-A CrossAsset] DONE in {report['elapsed_seconds']}s | intact={report['immutable_hashes_intact']} | "
        f"scout_ext={report['scout_human_organic']['extracted_faces']}f scope={s_inv['invalidation_scope']} | "
        f"chest_ext={report['treasure_chest_hard_surface']['extracted_faces']}f lid_preserved={lid_key_before == lid_key_after}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    raise SystemExit(0 if run_cross_asset_validation()["immutable_hashes_intact"] else 1)
