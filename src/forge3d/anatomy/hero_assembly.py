"""Universal R3-E Complete Hero Character Integration Orchestrator.

Chains:
  1. R3-D organic seam transition repair on a derived working high-res master (e.g. neck-to-torso)
  2. R3-D regional-budget optimization (~85k-95k tris balancing face, joints, body & limbs)
  3. R3-B functional facial anatomy (eyes, micro-scaled eyelids, zero-gap lips, buccal cheeks,
     mandible-fitted gums, varied interlocking fangs, muscular tongue)
  4. R3-C articulated extremity reconstruction (hands/claws & feet/toes with joint loops)
  5. Unified `CharacterRig` combining all facial + extremity bones & exported glTF Actions
  6. Fresh xatlas / Smart UV + 4K Cycles GPU high-to-low baking (with automatic 2K fallback on
     low VRAM/commit) + V5 texture transfer + painted-eye erasure + scaled eyelid textures
  7. Complete editable `.blend`, Godot-compatible GLB & full per-component triangle accounting.

Zero asset-specific coordinates, colors, or filenames live inside this module.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from forge3d.anatomy.eye_textures import (
    erase_painted_eyes_from_albedo,
    generate_species_eye_textures,
)
from forge3d.anatomy.extremity_schemas import ExtremityReconstructionPlan
from forge3d.anatomy.schemas import FacialAnatomyPlan
from forge3d.anatomy.topology import (
    TriangleBudgetProfile,
    compute_full_triangle_accounting,
    compute_regional_protection_zones,
)
from forge3d.blender.bridge import BlenderBridge
from forge3d.hardware.memory_telemetry import check_memory_headroom
from forge3d.texturing.uv_raster import rasterize_uv_position_normal

logger = logging.getLogger(__name__)


def assemble_complete_character(
    bridge: BlenderBridge,
    *,
    asset_name: str,
    highres_source_glb: str | Path,
    v5_textured_glb: str | Path | None,
    facial_plan: FacialAnatomyPlan,
    extremity_plan: ExtremityReconstructionPlan,
    budget_profile: TriangleBudgetProfile,
    output_dir: str | Path,
    neck_seam_origin_bl: list[float] | None = None,
    neck_seam_normal_bl: list[float] | None = None,
    neck_protected_aabbs_bl: list[Any] | None = None,
    texture_resolution: int = 4096,
    eye_texture_size: int = 512,
    base_skin_rgb: list[int] | None = None,
) -> dict[str, Any]:
    """Assemble a complete textured, rigged, animated hero character on derived working copies."""
    t0 = time.perf_counter()
    od = Path(output_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    hi_src = Path(highres_source_glb).resolve()
    if not hi_src.exists():
        raise FileNotFoundError(f"High-res source GLB missing: {hi_src}")

    report: dict[str, Any] = {
        "asset_name": asset_name,
        "highres_source_glb": str(hi_src),
        "stages": {},
    }

    # 1. R3-D organic neck/seam transition repair on derived high-res copy
    hi_work = hi_src
    if neck_seam_origin_bl and neck_seam_normal_bl:
        hi_repaired = od / f"{asset_name}_HighRes_NeckRepaired.glb"
        seam_res = bridge.execute_tool(
            "repair_organic_seam_transition",
            {
                "input_glb_path": str(hi_src),
                "output_glb_path": str(hi_repaired),
                "plane_origin_bl": neck_seam_origin_bl,
                "plane_normal_bl": neck_seam_normal_bl,
                "collar_half_width_m": 0.085,
                "max_lateral_radius_m": 0.28,
                "smooth_iterations": 10,
                "inflate_factor": 0.42,
                "protected_aabbs_bl": neck_protected_aabbs_bl or [],
                "export_normals": False,
            },
            timeout=300.0,
        )
        hi_work = hi_repaired
        report["stages"]["neck_seam_repair"] = seam_res

    # 2. R3-D balanced regional-budget proxy optimization
    zones = compute_regional_protection_zones(
        hi_work,
        budget_profile,
        facial_plan=facial_plan,
        extremity_plan=extremity_plan,
    )
    balanced_glb = od / f"{asset_name}_Balanced_Base.glb"
    opt_res = bridge.execute_tool(
        "optimize_regional_topology",
        {
            "input_glb_path": str(hi_work),
            "output_glb_path": str(balanced_glb),
            "target_triangles": int(budget_profile.target_total_triangles),
            "protection_zones": [z.model_dump() for z in zones],
            "convert_flat_tris_to_quads": False,
            "reproject_surface": True,
            "export_normals": True,
        },
        timeout=480.0,
    )
    report["stages"]["regional_topology"] = opt_res

    # 3. R3-B facial anatomy reconstruction onto balanced base
    eye_tex_dir = od / "eye_textures"
    eye_tex: dict[str, str] = {}
    if facial_plan.eye_spec is not None:
        eye_tex = generate_species_eye_textures(facial_plan.eye_spec, eye_tex_dir, texture_size=eye_texture_size)

    facial_blend = od / f"{asset_name}_Stage_Facial.blend"
    facial_glb = od / f"{asset_name}_Stage_Facial.glb"
    fac_res = bridge.execute_tool(
        "reconstruct_facial_anatomy",
        {
            "input_glb_path": str(balanced_glb),
            "plan_dict": facial_plan.model_dump(mode="json"),
            "eye_texture_paths": eye_tex,
            "output_blend_path": str(facial_blend),
            "output_rigged_glb_path": str(facial_glb),
            "base_skin_rgb": base_skin_rgb,
        },
        timeout=600.0,
    )
    report["stages"]["facial_anatomy"] = fac_res

    # 4. Bake 4K (or commit-safe 2K) V5 textures + high-res repaired normals onto Asset_Base_Skin
    eff_res = int(texture_resolution)
    if eff_res >= 4096:
        ok_mem, mem_msg, snap = check_memory_headroom(min_vram_free_mb=2048.0, min_commit_free_mb=5120.0)
        if not ok_mem:
            logger.warning("Falling back from 4K to 2K bake due to memory headroom: %s", mem_msg)
            eff_res = 2048
        report["memory_pre_bake"] = {"ok": ok_mem, "msg": mem_msg, "effective_res": eff_res, **snap.to_dict()}

    tex_dir = od / "textures_hero"
    tex_dir.mkdir(parents=True, exist_ok=True)
    albedo_final_str = ""
    orm_final_str = ""
    nrm_final_str = ""

    if v5_textured_glb is not None and Path(v5_textured_glb).exists():
        bake_res = bridge.execute_tool(
            "bake_v5_textures_onto_r3b_skin",
            {
                "blend_path": str(facial_blend),
                "v5_source_glb": str(Path(v5_textured_glb).resolve()),
                "highres_repaired_glb": str(hi_work),
                "output_dir": str(tex_dir),
                "resolution": eff_res,
                "padding_px": 16 if eff_res >= 4096 else 8,
            },
            timeout=1200.0,
        )
        albedo_p = Path(bake_res["albedo_raw_png"])
        if facial_plan.eye_spec is not None and albedo_p.exists() and Path(bake_res["uv_skin_glb"]).exists():
            pos_ws, _nrm_ws, isl_mask = rasterize_uv_position_normal(
                Path(bake_res["uv_skin_glb"]),
                resolution=eff_res,
            )
            albedo_clean = tex_dir / f"hero_skin_albedo_{eff_res}_eyes_erased.png"
            erase_stats = erase_painted_eyes_from_albedo(
                albedo_p, pos_ws, isl_mask, facial_plan.eye_spec, albedo_clean
            )
            albedo_p = albedo_clean
            bake_res["eye_erase"] = erase_stats
        albedo_final_str = str(albedo_p)
        orm_final_str = str(bake_res["orm_png"])
        nrm_final_str = str(bake_res["normal_png"])
        report["stages"]["texture_bake"] = bake_res

    # 5. Apply transferred PBR textures + export unified facial+extremity Hero Character!
    hero_blend = od / f"{asset_name}_Editable.blend"
    hero_glb = od / f"{asset_name}.glb"
    if albedo_final_str:
        apply_res = bridge.execute_tool(
            "apply_transferred_textures_to_blend",
            {
                "blend_path": str(facial_blend),
                "skin_albedo_path": albedo_final_str,
                "skin_orm_path": orm_final_str,
                "skin_normal_path": nrm_final_str,
                "output_blend_path": str(hero_blend),
                "output_textured_glb_path": str(od / f"{asset_name}_FacialOnly_Textured.glb"),
            },
            timeout=300.0,
        )
        report["stages"]["apply_textures"] = apply_res
        active_blend = hero_blend
    else:
        active_blend = facial_blend

    # 6. Merge R3-C articulated extremities & unify CharacterRig inside Blender
    ext_skin_tex: dict[str, str] | None = None
    if eye_tex.get("eyelid_base_color"):
        ext_skin_tex = {
            "base_color": eye_tex["eyelid_base_color"],
            "orm": eye_tex.get("eyelid_orm", ""),
            "normal_tangent": eye_tex.get("eyelid_normal_tangent", ""),
        }
    ext_stats = bridge.execute_tool(
        "attach_extremities_to_character_blend",
        {
            "blend_path": str(active_blend),
            "extremity_plan_dict": extremity_plan.model_dump(mode="json"),
            "output_blend_path": str(hero_blend),
            "output_glb_path": str(hero_glb),
            "skin_texture_paths": ext_skin_tex,
        },
        timeout=420.0,
    )
    report["stages"]["attach_extremities"] = ext_stats

    # Write manifest placeholder
    report["editable_blend"] = str(hero_blend)
    report["hero_glb"] = str(hero_glb)
    report["effective_texture_resolution"] = eff_res
    if hero_glb.exists():
        report["triangle_accounting"] = compute_full_triangle_accounting(hero_glb)
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (od / f"{asset_name}_assembly_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
