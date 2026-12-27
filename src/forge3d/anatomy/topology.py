"""Universal R3-D organic transition planning, deformation-zone protection & triangle accounting.

Zero asset-specific coordinates or hardcoded Drake assumptions. Derives deformation-critical
protection zones automatically from head/extremity frames and normalized body proportions,
computes configurable TriangleBudgetProfiles, and reports full per-component triangle counts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from forge3d.anatomy.extremity_schemas import ExtremityReconstructionPlan
from forge3d.anatomy.schemas import FacialAnatomyPlan
from forge3d.core.models import AssetCategory
from forge3d.texturing.schemas import FeatureProtectionZone

IntendedUseKind = Literal["hero_character", "npc_character", "prop", "environment", "low_poly", "custom"]


class TriangleBudgetProfile(BaseModel):
    """Configurable, asset-agnostic triangle budget profile separating style, use & resolution."""

    asset_category: AssetCategory = AssetCategory.CREATURE
    art_style: str = "stylized_realistic"
    intended_use: IntendedUseKind = "hero_character"
    camera_distance: Literal["closeup", "mid", "far"] = "closeup"
    target_total_triangles: int = Field(default=90000, ge=500, le=500000)
    head_max_share_pct: float = Field(default=42.0, ge=5.0, le=80.0)
    extremity_priority_weight: float = Field(default=0.22, ge=0.05, le=1.0)
    face_priority_weight: float = Field(default=0.26, ge=0.05, le=1.0)
    joint_priority_weight: float = Field(default=0.32, ge=0.05, le=1.0)


def recommend_triangle_budget(
    asset_category: AssetCategory,
    *,
    intended_use: IntendedUseKind = "hero_character",
    art_style: str = "stylized_realistic",
    camera_distance: Literal["closeup", "mid", "far"] = "closeup",
) -> TriangleBudgetProfile:
    """Return a sensible default TriangleBudgetProfile (never forcing one budget on all assets)."""
    style_scale = 0.25 if "low_poly" in art_style.lower() or intended_use == "low_poly" else 1.0
    cam_scale = {"closeup": 1.0, "mid": 0.62, "far": 0.30}[camera_distance]

    if asset_category in (AssetCategory.CREATURE, AssetCategory.CHARACTER, AssetCategory.ORGANIC):
        base = 92000 if intended_use == "hero_character" else 42000
    elif asset_category in (AssetCategory.PROP, AssetCategory.FURNITURE_PROP, AssetCategory.WEAPON_EQUIPMENT):
        base = 14000 if intended_use in ("hero_character", "prop") else 6000
    elif asset_category in (AssetCategory.ARCHITECTURE, AssetCategory.ENVIRONMENT, AssetCategory.VEHICLE_MECHANICAL):
        base = 55000 if intended_use == "hero_character" else 28000
    else:
        base = 30000

    target = max(1000, int(round(base * style_scale * cam_scale / 500.0) * 500))
    return TriangleBudgetProfile(
        asset_category=asset_category,
        art_style=art_style,
        intended_use=intended_use,
        camera_distance=camera_distance,
        target_total_triangles=target,
    )


def compute_regional_protection_zones(
    mesh_path: str | Path,
    budget: TriangleBudgetProfile,
    *,
    facial_plan: FacialAnatomyPlan | None = None,
    extremity_plan: ExtremityReconstructionPlan | None = None,
) -> list[FeatureProtectionZone]:
    """Derive deformation-critical protection zones automatically from frames & body proportions."""
    sc = trimesh.load(str(Path(mesh_path).resolve()), force="scene", process=False)
    if not isinstance(sc, trimesh.Scene):
        sc = trimesh.Scene(geometry={"Asset": sc})
    pts_list = [
        trimesh.transform_points(np.asarray(g.vertices, dtype=np.float64), sc.graph.get(nd)[0])
        for nd in sc.graph.nodes_geometry
        for g in [sc.geometry[sc.graph.get(nd)[1]]]
        if isinstance(g, trimesh.Trimesh) and len(g.vertices)
    ]
    if not pts_list:
        return []
    v_gltf = np.concatenate(pts_list, axis=0)
    # glTF Y-up -> Blender Z-up
    vb = np.stack([v_gltf[:, 0], -v_gltf[:, 2], v_gltf[:, 1]], axis=1)
    bmin = vb.min(axis=0)
    bmax = vb.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-4)
    cx = float(np.median(vb[:, 0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0, h = float(bmin[2]), float(ext[2])
    w, d = float(ext[0]), float(ext[1])

    zones: list[FeatureProtectionZone] = []

    if facial_plan is not None and facial_plan.head_frame is not None and facial_plan.eye_spec is not None:
        r_e = float(facial_plan.eye_spec.eyeball_radius)
        for tag, ctr in (("eyelids_left", facial_plan.eye_spec.left_center_bl), ("eyelids_right", facial_plan.eye_spec.right_center_bl)):
            pad = r_e * 2.2
            zones.append(
                FeatureProtectionZone(
                    label=tag,
                    bounds_min=[round(ctr[0] - pad, 4), round(ctr[1] - pad, 4), round(ctr[2] - pad * 0.85, 4)],
                    bounds_max=[round(ctr[0] + pad, 4), round(ctr[1] + pad, 4), round(ctr[2] + pad * 0.85, 4)],
                    weight=round(budget.face_priority_weight, 3),
                    reason="Deformation-critical orbital socket & eyelid ring",
                )
            )
        hf = facial_plan.head_frame
        # Moderate overall head budget cap to prevent starving body/extremities
        zones.append(
            FeatureProtectionZone(
                label="head_balanced_cap",
                bounds_min=[round(x, 4) for x in hf.bounds_min_bl],
                bounds_max=[round(x, 4) for x in hf.bounds_max_bl],
                weight=round(min(0.36, budget.face_priority_weight + 0.08), 3),
                reason="Balanced regional head share (reserves majority budget for body & limbs)",
            )
        )
        # Neck seam collar
        nz = float(hf.bounds_min_bl[2])
        zones.append(
            FeatureProtectionZone(
                label="neck_transition",
                bounds_min=[round(cx - w * 0.22, 4), round(hf.origin_bl[1] - d * 0.28, 4), round(nz - h * 0.06, 4)],
                bounds_max=[round(cx + w * 0.22, 4), round(hf.origin_bl[1] + d * 0.25, 4), round(nz + h * 0.05, 4)],
                weight=round(budget.joint_priority_weight, 3),
                reason="Organic neck-to-torso transition collar",
            )
        )

    if extremity_plan is not None:
        for esp in extremity_plan.extremities:
            bc = esp.boundary_center_bl
            pad = max(esp.wrist_radius_major, esp.palm_width * 0.65) * 1.4
            zones.append(
                FeatureProtectionZone(
                    label=f"joint_{esp.kind}",
                    bounds_min=[round(bc[0] - pad, 4), round(bc[1] - pad, 4), round(bc[2] - pad, 4)],
                    bounds_max=[round(bc[0] + pad, 4), round(bc[1] + pad, 4), round(bc[2] + pad, 4)],
                    weight=round(budget.extremity_priority_weight, 3),
                    reason=f"Wrist/ankle deformation collar for {esp.kind}",
                )
            )

    if budget.asset_category in (AssetCategory.CHARACTER, AssetCategory.CREATURE, AssetCategory.ORGANIC):
        # Normalized major limb joint bands (shoulders, elbows, hips, knees)
        for lbl, z_lo, z_hi in (
            ("shoulders_band", 0.60, 0.72),
            ("elbows_hips_band", 0.34, 0.48),
            ("knees_band", 0.16, 0.26),
        ):
            zones.append(
                FeatureProtectionZone(
                    label=lbl,
                    bounds_min=[round(cx - w * 0.48, 4), round(cy - d * 0.42, 4), round(z0 + z_lo * h, 4)],
                    bounds_max=[round(cx + w * 0.48, 4), round(cy + d * 0.42, 4), round(z0 + z_hi * h, 4)],
                    weight=round(budget.joint_priority_weight * 0.85, 3),
                    reason=f"Normalized deformation zone: {lbl}",
                )
            )

    return zones


def compute_full_triangle_accounting(glb_path: str | Path) -> dict[str, Any]:
    """Return exact per-component and grand-total triangle/vertex accounting for any GLB."""
    p = Path(glb_path).resolve()
    sc = trimesh.load(str(p), force="scene", process=False)
    if not isinstance(sc, trimesh.Scene):
        sc = trimesh.Scene(geometry={"Asset": sc})

    components: dict[str, dict[str, int]] = {}
    total_verts = 0
    total_tris = 0
    for nd in sc.graph.nodes_geometry:
        _xf, gn = sc.graph.get(nd)
        g = sc.geometry[gn]
        if isinstance(g, trimesh.Trimesh):
            nv, nf = int(len(g.vertices)), int(len(g.faces))
            components[str(nd)] = {"vertices": nv, "triangles": nf}
            total_verts += nv
            total_tris += nf

    return {
        "glb_path": str(p),
        "file_size_bytes": int(p.stat().st_size),
        "component_count": len(components),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "components": components,
    }
