"""Bounded multi-candidate parameter generator for Milestone 4B deformation operations."""

from __future__ import annotations

from typing import Any

from forge3d.refinement.schemas import SilhouetteCorrectionPlan


def generate_deformation_candidates(
    plan: SilhouetteCorrectionPlan,
    *,
    max_candidates: int = 3,
    max_displacement_norm: float = 0.12,
) -> list[tuple[str, dict[str, Any]]]:
    """Generate 2–3 conservative parameter variations starting from the same accepted mesh.

    Returns list of (label, tool_params) tuples for ``deform_localized_region``.
    """
    if not plan.safe or plan.mask_spec is None:
        return []

    templates = (
        ("cand_conservative", 0.65, 0.90, "smoothstep", 1, 0.18),
        ("cand_balanced", 0.90, 1.05, "smoothstep", 1, 0.22),
        ("cand_broad_gaussian", 0.80, 1.20, "gaussian", 2, 0.20),
    )
    cap = max(1, min(len(templates), int(max_candidates)))
    out: list[tuple[str, dict[str, Any]]] = []
    for label, s_mult, r_mult, falloff, sm_passes, sm_fac in templates[:cap]:
        ms = plan.mask_spec.model_dump()
        ms["falloff_profile"] = falloff
        ms["falloff_radius_norm"] = round(min(0.45, float(ms["falloff_radius_norm"]) * r_mult), 4)
        ms["mask_id"] = f"{plan.mask_spec.mask_id}_{label}"
        ms["target_group_name"] = f"Forge3D_Target_{label}"
        ms["lock_group_name"] = f"Forge3D_Lock_{label}"

        cps = []
        for cp in plan.control_points:
            dlt = [round(float(x) * s_mult, 6) for x in cp.displacement_blender]
            cps.append(
                {
                    "position_blender": list(cp.position_blender),
                    "displacement_blender": dlt,
                    "radius_norm": round(min(0.45, float(cp.radius_norm) * r_mult), 4),
                }
            )
        signed_disp = max(
            -float(max_displacement_norm),
            min(float(max_displacement_norm), float(plan.displacement_scale_norm) * s_mult),
        )
        params: dict[str, Any] = {
            "mode": plan.mode,
            "mask_spec": ms,
            "displacement_scale_norm": round(signed_disp, 5),
            "max_displacement_norm": float(max_displacement_norm),
            "direction_blender": list(plan.direction_blender) if plan.direction_blender else None,
            "control_points_blender": cps,
            "transition_smoothing_passes": sm_passes,
            "smoothing_factor": sm_fac,
            "enforce_internal_safety": True,
        }
        out.append((label, params))
    return out
