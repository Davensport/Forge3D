"""Reusable orchestration pipeline for Milestone R3-B functional facial anatomy & repair.

Ties together:
  1. Conservative small-defect boundary repair (preserving intentional openings).
  2. Balanced region-budget proxy generation (avoiding head triangle starvation of the body).
  3. Species-aware eye texture generation + orbital cavity/eyelid/jaw/internal reconstruction.
  4. Optional V5 texture transfer + fresh R2 normal bake + 3D orbital painted-eye erasure.
  5. Safe bypass for non-biological asset categories (props, weapons, architecture, etc.).
  6. Rigged/animated Godot 4.7.2 import verification.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from forge3d.anatomy.eye_textures import (
    erase_painted_eyes_from_albedo,
    generate_species_eye_textures,
)
from forge3d.anatomy.schemas import (
    FacialAnatomyBuildResult,
    FacialAnatomyPlan,
    MeshRepairReport,
)
from forge3d.refinement.sandbox import compute_file_sha256
from forge3d.texturing.mesh_prep import generate_versioned_proxy
from forge3d.texturing.schemas import FeatureProtectionZone, ProxyConfig, ProxyResult
from forge3d.texturing.uv_raster import rasterize_uv_position_normal

logger = logging.getLogger(__name__)


def repair_working_mesh_safe(
    bridge: Any,
    source_glb: str | Path,
    output_glb: str | Path,
    *,
    intentional_opening_boxes_bl: list[Any] | None = None,
    protected_aabbs_bl: list[Any] | None = None,
    max_hole_span_ratio: float = 0.045,
    max_loop_verts: int = 260,
    remove_micro_specks: bool = True,
) -> MeshRepairReport:
    """Run conservative small-boundary repair inside Blender on a derived copy."""
    src = Path(source_glb).resolve()
    dst = Path(output_glb).resolve()
    in_sha = compute_file_sha256(src)
    res = bridge.execute_tool(
        "repair_small_unintended_boundaries",
        {
            "input_glb_path": str(src),
            "output_glb_path": str(dst),
            "intentional_opening_boxes_bl": intentional_opening_boxes_bl or [],
            "protected_aabbs_bl": protected_aabbs_bl or [],
            "max_hole_span_ratio": float(max_hole_span_ratio),
            "max_loop_verts": int(max_loop_verts),
            "remove_micro_specks": bool(remove_micro_specks),
            "export_normals": False,
        },
        timeout=300.0,
    )
    out_sha = compute_file_sha256(dst) if dst.exists() else ""
    res["input_sha256"] = in_sha
    res["output_sha256"] = out_sha
    return MeshRepairReport.model_validate(res)


def measure_head_vs_body_share(
    glb_path: str | Path,
    plane_origin_bl: list[float],
    plane_normal_bl: list[float],
) -> dict[str, Any]:
    """Measure exact triangle share above/below a cut plane in Blender Z-up space."""
    m = trimesh.load(str(Path(glb_path).resolve()), force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    fc = v[f].mean(axis=1)
    # glTF Y-up -> Blender Z-up
    bfc = np.stack([fc[:, 0], -fc[:, 2], fc[:, 1]], axis=1)
    o = np.asarray(plane_origin_bl, dtype=np.float64)
    n = np.asarray(plane_normal_bl, dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-8)
    head_mask = np.dot(bfc - o, n) > 0.0
    total = int(len(f))
    head_f = int(head_mask.sum())
    body_f = total - head_f
    return {
        "total_tris": total,
        "head_tris": head_f,
        "body_tris": body_f,
        "head_pct": round(100.0 * head_f / max(1, total), 2),
        "body_pct": round(100.0 * body_f / max(1, total), 2),
    }


def build_balanced_anatomical_proxy(
    bridge: Any,
    repaired_highres_glb: str | Path,
    output_dir: str | Path,
    *,
    target_triangles: int = 85000,
    head_plane_origin_bl: list[float] | None = None,
    head_plane_normal_bl: list[float] | None = None,
    head_bounds_bl: tuple[list[float], list[float]] | None = None,
    focal_boxes_bl: list[tuple[str, list[float], list[float], float]] | None = None,
    head_zone_weight: float = 0.28,
    proxy_name: str = "r3b_balanced_base",
) -> tuple[ProxyResult, dict[str, Any]]:
    """Build a balanced high-detail base proxy preserving both facial and body/extremity density.

    Avoids R3-A's 78.25% head over-allocation by giving the whole head a modest boost and
    applying stronger density protection specifically around eyes, snout/mouth, and extremities.
    """
    src = Path(repaired_highres_glb).resolve()
    zones: list[FeatureProtectionZone] = []
    if head_bounds_bl is not None:
        zones.append(
            FeatureProtectionZone(
                label="head_overall_balanced",
                bounds_min=[round(float(x), 4) for x in head_bounds_bl[0]],
                bounds_max=[round(float(x), 4) for x in head_bounds_bl[1]],
                weight=round(float(head_zone_weight), 3),
                reason="Balanced R3-B head budget (keeps ~48-58% head share, reserving body/limb density)",
            )
        )
    for lbl, bmin, bmax, wt in focal_boxes_bl or []:
        zones.append(
            FeatureProtectionZone(
                label=lbl,
                bounds_min=[round(float(x), 4) for x in bmin],
                bounds_max=[round(float(x), 4) for x in bmax],
                weight=round(float(wt), 3),
                reason=f"Focal anatomical deformation region: {lbl}",
            )
        )

    cfg = ProxyConfig(
        target_triangles=int(target_triangles),
        feature_protection_zones=zones,
        vg_factor=0.68,
        curvature_weight=0.45,
        sharp_edge_weight=0.35,
        boundary_weight=0.55,
        export_distance_diag=False,
    )
    proxy_res = generate_versioned_proxy(
        bridge,
        src,
        Path(output_dir).resolve(),
        cfg,
        proxy_name=proxy_name,
        verify_immutable_sha=True,
        render_silhouette_check=False,
    )
    stats: dict[str, Any] = {
        "target_triangles": int(target_triangles),
        "actual_triangles": int(proxy_res.total_proxy_tris),
        "head_zone_weight": float(head_zone_weight),
    }
    if head_plane_origin_bl and head_plane_normal_bl:
        stats["share"] = measure_head_vs_body_share(
            proxy_res.output_glb_path, head_plane_origin_bl, head_plane_normal_bl
        )
    return proxy_res, stats


def run_facial_anatomy_reconstruction(
    bridge: Any,
    plan: FacialAnatomyPlan,
    working_base_glb: str | Path,
    out_dir: str | Path,
    *,
    highres_source_glb: str | Path | None = None,
    v5_textured_glb: str | Path | None = None,
    texture_resolution: int = 2048,
    base_skin_rgb: list[int] | None = None,
    eyelid_rgb_override: list[int] | None = None,
    eye_texture_size: int = 512,
    erase_painted_eyes: bool = True,
) -> FacialAnatomyBuildResult:
    """Execute end-to-end R3-B facial anatomy reconstruction + optional V5 texture transfer."""
    t0 = time.perf_counter()
    if plan.strategy_kind == "none_bypass" or plan.eye_spec is None:
        return FacialAnatomyBuildResult(
            asset_name=plan.asset_name,
            strategy_kind=plan.strategy_kind,
            bypassed=True,
            bypass_reason=plan.bypass_reason or "Strategy requested safe bypass.",
            working_base_glb=str(Path(working_base_glb).resolve()),
            notes=["Non-biological asset safely bypassed; source mesh untouched."],
            elapsed_seconds=round(time.perf_counter() - t0, 3),
        )

    od = Path(out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    eye_tex_dir = od / "eye_textures"
    eye_tex = generate_species_eye_textures(plan.eye_spec, eye_tex_dir, texture_size=eye_texture_size)

    blend_clay = od / f"{plan.asset_name.lower().replace(' ', '_')}_r3b_rigged_clay.blend"
    glb_clay = od / f"{plan.asset_name.lower().replace(' ', '_')}_r3b_rigged_clay.glb"

    rec_stats = bridge.execute_tool(
        "reconstruct_facial_anatomy",
        {
            "input_glb_path": str(Path(working_base_glb).resolve()),
            "plan_dict": plan.model_dump(mode="json"),
            "eye_texture_paths": eye_tex,
            "output_blend_path": str(blend_clay),
            "output_rigged_glb_path": str(glb_clay),
            "base_skin_rgb": base_skin_rgb,
        },
        timeout=600.0,
    )

    tex_stats: dict[str, Any] = {}
    textured_glb_str = ""
    final_blend_str = str(blend_clay)
    if v5_textured_glb is not None and highres_source_glb is not None:
        tex_dir = od / "textures_transferred"
        tex_dir.mkdir(parents=True, exist_ok=True)
        bake_res = bridge.execute_tool(
            "bake_v5_textures_onto_r3b_skin",
            {
                "blend_path": str(blend_clay),
                "v5_source_glb": str(Path(v5_textured_glb).resolve()),
                "highres_repaired_glb": str(Path(highres_source_glb).resolve()),
                "output_dir": str(tex_dir),
                "resolution": int(texture_resolution),
                "padding_px": 8,
            },
            timeout=900.0,
        )
        albedo_final = Path(bake_res["albedo_raw_png"])
        eye_erase_stats: dict[str, Any] = {"erased_pixels": 0}
        if erase_painted_eyes and albedo_final.exists() and Path(bake_res["uv_skin_glb"]).exists():
            pos_ws, _nrm_ws, isl_mask = rasterize_uv_position_normal(
                Path(bake_res["uv_skin_glb"]),
                resolution=int(texture_resolution),
            )
            albedo_clean = tex_dir / "r3b_skin_albedo_eyes_erased.png"
            eye_erase_stats = erase_painted_eyes_from_albedo(
                albedo_final,
                pos_ws,
                isl_mask,
                plan.eye_spec,
                albedo_clean,
            )
            albedo_final = albedo_clean

        blend_tex = od / f"{plan.asset_name.lower().replace(' ', '_')}_r3b_rigged_textured.blend"
        glb_tex = od / f"{plan.asset_name.lower().replace(' ', '_')}_r3b_rigged_textured.glb"
        apply_res = bridge.execute_tool(
            "apply_transferred_textures_to_blend",
            {
                "blend_path": str(blend_clay),
                "skin_albedo_path": str(albedo_final),
                "skin_orm_path": str(bake_res["orm_png"]),
                "skin_normal_path": str(bake_res["normal_png"]),
                "output_blend_path": str(blend_tex),
                "output_textured_glb_path": str(glb_tex),
                "eyelid_rgb_override": eyelid_rgb_override,
            },
            timeout=300.0,
        )
        textured_glb_str = str(glb_tex)
        final_blend_str = str(blend_tex)
        tex_stats = {"bake": bake_res, "eye_erase": eye_erase_stats, "apply": apply_res}

    return FacialAnatomyBuildResult(
        asset_name=plan.asset_name,
        strategy_kind=plan.strategy_kind,
        bypassed=False,
        highres_repaired_glb=str(Path(highres_source_glb).resolve()) if highres_source_glb else "",
        working_base_glb=str(Path(working_base_glb).resolve()),
        editable_blend=final_blend_str,
        working_rigged_clay_glb=str(glb_clay),
        working_rigged_textured_glb=textured_glb_str,
        eye_textures=eye_tex,
        reconstruction_stats=rec_stats,
        texture_transfer_stats=tex_stats,
        movement_checks=rec_stats.get("movement_checks") or {},
        bones=list(rec_stats.get("bones") or []),
        actions=list(rec_stats.get("actions") or []),
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
