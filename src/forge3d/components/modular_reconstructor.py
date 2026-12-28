"""Production universal modular asset reconstructor (Hybrid & Modular modes).

Orchestrates:
  1. Component identification (automatic geometry + reference cues + optional user overrides)
  2. Global triangle-budget allocation across components (never multiplies budget by part count!)
  3. Dispatch to pure Blender 5.2 modular reconstruction tools (preserving original mesh intact)
  4. Companion metadata emission (articulation, provenance, materials, physics hints)
  5. Spatial, motion, clearance & budget validation
  6. Updating the project's AssemblyGraph so the Components tab immediately shows all parts
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from forge3d.blender.bridge import BlenderBridge
from forge3d.components.assembly_graph import ComponentWorkspaceManager
from forge3d.components.identifier import identify_asset_components
from forge3d.components.schemas import (
    AssemblyGraph,
    AttachmentSocket,
    ComponentDetectionReport,
    ComponentNode,
    DetectedComponentCandidate,
    GenerationMode,
    Transform3D,
)
from forge3d.components.spatial_validator import validate_modular_assembly, write_companion_metadata
from forge3d.core.models import AssetCategory, new_id, utc_now_iso
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


def allocate_modular_triangle_budgets(
    candidates: list[DetectedComponentCandidate],
    total_target_triangles: int,
) -> dict[str, int]:
    """Distribute a global triangle budget across components proportionally (never multiplies)."""
    active = [c for c in candidates if c.selected_for_reconstruction]
    if not active:
        return {}
    weights: dict[str, float] = {}
    for c in active:
        if c.suggested_method == "symmetric_instance":
            weights[c.candidate_key] = 0.0  # instanced geometry adds zero unique mesh cost
            continue
        role = c.role_tag.lower()
        if role in ("cargo_body", "structure"):
            w = 3.2
        elif role in ("wheel", "blade"):
            w = 1.6
        elif role in ("drawer", "crossguard", "grip", "chest"):
            w = 0.85
        elif role in ("axle", "frame", "handle", "pommel", "mortar", "book"):
            w = 0.55
        elif role in ("bottle", "candleholder", "scroll", "book_stack", "gemstone"):
            w = 0.40
        else:
            w = 1.0
        weights[c.candidate_key] = w
    w_sum = max(sum(weights.values()), 1e-6)
    budgets: dict[str, int] = {}
    for c in active:
        if weights[c.candidate_key] <= 0.0:
            budgets[c.candidate_key] = 0
        else:
            budgets[c.candidate_key] = max(160, int(round(total_target_triangles * weights[c.candidate_key] / w_sum)))
    return budgets


def _collect_reference_paths(project: ProjectManager | None) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    if project is None:
        return refs
    for r in project.metadata.references:
        for rel in (r.processed_rel_path, r.original_rel_path):
            if rel:
                p = project.root_dir / rel
                if p.exists():
                    refs[r.slot.value.lower()] = p.resolve()
                    break
    return refs


def run_modular_reconstruction(
    bridge: BlenderBridge,
    source_glb_path: str | Path,
    output_dir: str | Path,
    *,
    asset_name: str,
    asset_category: AssetCategory = AssetCategory.PROP,
    generation_mode: GenerationMode = "hybrid",
    target_triangles: int = 60000,
    reference_paths: dict[str, Path] | None = None,
    project: ProjectManager | None = None,
    user_overrides: list[dict[str, Any]] | None = None,
    force_stacked_split: bool = False,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run universal detection -> Blender modular reconstruction -> spatial validation -> AssemblyGraph."""
    t0 = time.perf_counter()
    src_glb = Path(source_glb_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = reference_paths if reference_paths is not None else _collect_reference_paths(project)

    def _emit(msg: str, frac: float) -> None:
        if progress_cb:
            progress_cb(msg, frac)

    _emit("Identifying logical components & symmetry…", 0.08)
    detection: ComponentDetectionReport = identify_asset_components(
        src_glb,
        reference_paths=refs,
        asset_category=asset_category,
        user_overrides=user_overrides,
    )
    budgets = allocate_modular_triangle_budgets(detection.candidates, target_triangles)

    # Save detection report immediately for auditability/provenance
    det_path = out_dir / "component_detection_report.json"
    det_path.write_text(json.dumps(detection.model_dump(mode="json"), indent=2), encoding="utf-8")

    # Honor compact static prop recommendation in Hybrid mode unless user forces Modular
    if (
        generation_mode == "hybrid"
        and detection.detected_archetype == "compact_static_prop"
        and not force_stacked_split
        and not user_overrides
    ):
        return {
            "ok": True,
            "skipped_modular": True,
            "reason": detection.recommendation_reason,
            "detection_report": detection.model_dump(mode="json"),
            "detection_report_path": str(det_path),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }

    out_glb = out_dir / f"{asset_name}_modular.glb"
    out_blend = out_dir / f"{asset_name}_modular.blend"
    companion_path = out_dir / f"{asset_name}_modular.forge3d_modular.json"

    _emit(f"Reconstructing {detection.detected_archetype.replace('_', ' ')} components in Blender 5.2…", 0.28)
    # Ensure compact shared procedural PBR texture library (512x512, < 3 MB total)
    from forge3d.components.modular_textures import ensure_modular_texture_library

    tex_lib_dir = out_dir / "shared_textures"
    ensure_modular_texture_library(tex_lib_dir, resolution=512)

    params_common = {
        "source_glb_path": str(src_glb),
        "output_glb_path": str(out_glb),
        "output_blend_path": str(out_blend),
        "asset_name": asset_name,
        "candidates": [c.model_dump(mode="json") for c in detection.candidates],
        "triangle_budgets": budgets,
        "texture_library_dir": str(tex_lib_dir),
    }

    if detection.detected_archetype == "wheeled_vehicle":
        bl_res = bridge.execute_tool("reconstruct_wheeled_assembly", params_common, timeout=360.0)
    elif detection.detected_archetype == "multi_deck_workbench":
        bl_res = bridge.execute_tool("reconstruct_workbench_assembly", params_common, timeout=360.0)
    elif detection.detected_archetype == "elongated_weapon":
        bl_res = bridge.execute_tool("reconstruct_weapon_assembly", params_common, timeout=360.0)
    else:
        bl_res = bridge.execute_tool("reconstruct_stacked_prop_assembly", params_common, timeout=360.0)

    _emit("Writing companion articulation metadata & validating assembly…", 0.78)
    companion = {
        "schema_version": 1,
        "asset_name": asset_name,
        "asset_category": asset_category.value,
        "generation_mode": generation_mode,
        "detected_archetype": detection.detected_archetype,
        "source_glb_path": str(src_glb),
        "source_sha256": compute_file_sha256(src_glb),
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "glb_limitations_note": (
            "glTF/GLB preserves hierarchy, local pivots, mesh instancing, materials, and Socket_* empties. "
            "Physics rigid-body detachment, linear-slide limits, and equipment-grip semantics are stored "
            "in this companion JSON and consumed by Forge3D/Godot showcase scripts."
        ),
        "components": [
            {
                "key": c.candidate_key,
                "name": c.name,
                "role_tag": c.role_tag,
                "provenance": c.provenance,
                "confidence": c.confidence,
                "relationship_kind": c.relationship_kind,
                "parent_key": c.parent_key,
                "suggested_method": c.suggested_method,
                "articulation": c.articulation.model_dump(mode="json"),
                "material_profile": c.material_profile.model_dump(mode="json"),
                "triangle_budget": budgets.get(c.candidate_key, 0),
                "evidence": c.evidence,
            }
            for c in detection.candidates
        ],
        "blender_report": bl_res,
        "created_at": utc_now_iso(),
    }
    write_companion_metadata(companion_path, companion)

    # Quantitative spatial, wheel-spin, clearance, drawer & budget validation
    val = validate_modular_assembly(
        out_glb,
        companion_meta=companion,
        target_triangle_budget=target_triangles,
    )
    companion["spatial_validation"] = val
    write_companion_metadata(companion_path, companion)

    # Update project's AssemblyGraph so Components tab reflects all modular parts live!
    assembly_id = ""
    if project is not None:
        mgr = ComponentWorkspaceManager(project)
        graph = _build_assembly_graph_from_detection(
            project,
            asset_name=asset_name,
            asset_category=asset_category,
            generation_mode=generation_mode,
            source_glb=src_glb,
            modular_glb=out_glb,
            detection=detection,
            budgets=budgets,
        )
        mgr.save_assembly(graph)
        assembly_id = graph.assembly_id

    _emit("Modular reconstruction complete.", 1.0)
    return {
        "ok": bool(val.get("ok")),
        "skipped_modular": False,
        "detected_archetype": detection.detected_archetype,
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "companion_metadata_path": str(companion_path),
        "detection_report_path": str(det_path),
        "detection_report": detection.model_dump(mode="json"),
        "blender_report": bl_res,
        "spatial_validation": val,
        "assembly_id": assembly_id,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _build_assembly_graph_from_detection(
    project: ProjectManager,
    *,
    asset_name: str,
    asset_category: AssetCategory,
    generation_mode: GenerationMode,
    source_glb: Path,
    modular_glb: Path,
    detection: ComponentDetectionReport,
    budgets: dict[str, int],
) -> AssemblyGraph:
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(project.root_dir.resolve()))
        except ValueError:
            return str(p.resolve())

    mod_sha = compute_file_sha256(modular_glb) if modular_glb.exists() else ""
    src_sha = compute_file_sha256(source_glb) if source_glb.exists() else ""

    graph = AssemblyGraph(
        assembly_id=new_id("asm"),
        name=asset_name,
        asset_category=asset_category.value,
        original_source_rel_path=_rel(source_glb),
        original_source_sha256=src_sha,
        assembled_master_rel_path=_rel(modular_glb),
        assembled_master_sha256=mod_sha,
        generation_mode=generation_mode,
        detection_report=detection,
    )

    key_to_cid: dict[str, str] = {}
    root_cid = ""
    for cand in detection.candidates:
        cid = new_id("comp")
        key_to_cid[cand.candidate_key] = cid
        if not cand.parent_key and not root_cid:
            root_cid = cid

    if not root_cid and detection.candidates:
        root_cid = key_to_cid[detection.candidates[0].candidate_key]
    graph.root_component_id = root_cid

    for cand in detection.candidates:
        cid = key_to_cid[cand.candidate_key]
        parent_cid = key_to_cid.get(cand.parent_key) if cand.parent_key else None
        is_root = cid == root_cid
        sock_id: str | None = None
        if not is_root and parent_cid:
            sock = AttachmentSocket(
                socket_id=new_id("sock"),
                owner_component_id=parent_cid,
                name=cand.candidate_key,
                local_transform=Transform3D(position=list(cand.pivot_blender)),
                interface_normal=list(cand.articulation.axis_blender),
                compatibility_tags=[cand.role_tag, cand.relationship_kind],
                attachment_mode="rigid_socket",
                notes=cand.articulation.companion_notes,
            )
            graph.sockets[sock.socket_id] = sock
            sock_id = sock.socket_id

        node = ComponentNode(
            component_id=cid,
            name=cand.name,
            role_tag=cand.role_tag,
            parent_component_id=parent_cid,
            attached_socket_id=sock_id,
            assembly_mode="root" if is_root else "rigid_socket",
            source_type="procedural" if cand.suggested_method in ("procedural_parametric", "geometric_fit") else "extracted",
            active_mesh_rel_path=_rel(modular_glb),
            active_sha256=mod_sha,
            local_transform=Transform3D(position=list(cand.pivot_blender)),
            attached=True,
            assembly_state="assembled",
            status="fitted",
            generation_method=cand.suggested_method,
            identification_provenance=cand.provenance,
            confidence_score=cand.confidence,
            relationship_kind=cand.relationship_kind,
            articulation=cand.articulation,
            material_profile=cand.material_profile,
            triangle_budget_allocated=budgets.get(cand.candidate_key, 0),
            notes="; ".join(cand.evidence[:3]),
        )
        graph.nodes[cid] = node

    return graph
