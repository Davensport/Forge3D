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
    *,
    reconstruction_profile: str = "fidelity_hybrid",
) -> dict[str, int]:
    """Distribute a global triangle budget across components proportionally (never multiplies).

    In `fidelity_hybrid` mode, `total_target_triangles` acts as a maximum available resource:
    preserved `extract_and_repair` primary bodies retain up to ~74% of budget rather than being
    decimated down to a coarse primitive count!
    """
    active = [c for c in candidates if c.selected_for_reconstruction]
    if not active:
        return {}
    weights: dict[str, float] = {}
    for c in active:
        if c.suggested_method == "symmetric_instance" or c.reconstruction_strategy == "library_reuse":
            weights[c.candidate_key] = 0.0  # instanced geometry adds zero unique mesh cost
            continue
        role = c.role_tag.lower()
        if reconstruction_profile == "fidelity_hybrid" and c.reconstruction_strategy in ("preserve", "extract_and_repair") and role in ("cargo_body", "structure"):
            w = 9.0
        elif reconstruction_profile == "fidelity_hybrid" and c.reconstruction_strategy in ("preserve", "extract_and_repair") and role in ("crossguard", "grip", "pommel", "chest", "book"):
            w = 1.6
        elif role in ("cargo_body", "structure"):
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
    texture_resolution: int = 1024,
    gem_variant: str = "emerald",
    reference_paths: dict[str, Path] | None = None,
    project: ProjectManager | None = None,
    user_overrides: list[dict[str, Any]] | None = None,
    force_stacked_split: bool = False,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run universal detection -> Blender modular reconstruction -> fidelity + spatial validation -> AssemblyGraph."""
    t0 = time.perf_counter()
    src_glb = Path(source_glb_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = reference_paths if reference_paths is not None else _collect_reference_paths(project)
    reconstruction_profile = "draft_primitive" if generation_mode == "draft_modular" else "fidelity_hybrid"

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
    budgets = allocate_modular_triangle_budgets(
        detection.candidates, target_triangles, reconstruction_profile=reconstruction_profile
    )

    # Save detection report immediately for auditability/provenance
    det_path = out_dir / "component_detection_report.json"
    det_path.write_text(json.dumps(detection.model_dump(mode="json"), indent=2), encoding="utf-8")

    # Honor compact static prop recommendation in Hybrid mode unless user forces Modular
    if (
        generation_mode in ("hybrid",)
        and detection.detected_archetype == "compact_static_prop"
        and not force_stacked_split
        and not user_overrides
    ):
        return {
            "ok": True,
            "skipped_modular": True,
            "reconstruction_profile": reconstruction_profile,
            "reason": detection.recommendation_reason,
            "detection_report": detection.model_dump(mode="json"),
            "detection_report_path": str(det_path),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }

    out_glb = out_dir / f"{asset_name}_modular.glb"
    out_blend = out_dir / f"{asset_name}_modular.blend"
    companion_path = out_dir / f"{asset_name}_modular.forge3d_modular.json"

    # Build texture library matching selected profile:
    # - draft_modular: compact 512px procedural textures
    # - hybrid / modular (fidelity_hybrid): 1K/2K master-harmonized PBR textures derived from source GLB + refs!
    tex_lib_dir = out_dir / "shared_textures"
    harmonized_dir = ""
    if reconstruction_profile == "draft_primitive":
        _emit("Generating compact 512px draft PBR textures…", 0.18)
        from forge3d.components.modular_textures import ensure_modular_texture_library

        ensure_modular_texture_library(tex_lib_dir, resolution=512)
    else:
        _emit(f"Extracting master palette & synthesizing {min(2048, int(texture_resolution))}px harmonized PBR textures…", 0.18)
        from forge3d.components.fidelity_texturing import generate_harmonized_component_textures

        h_dir = out_dir / "harmonized_textures"
        generate_harmonized_component_textures(
            src_glb,
            h_dir,
            reference_paths=refs,
            resolution=min(1024, max(512, int(texture_resolution))),
        )
        harmonized_dir = str(h_dir)

    _emit(f"Reconstructing {detection.detected_archetype.replace('_', ' ')} ({reconstruction_profile}) in Blender 5.2…", 0.34)
    params_common = {
        "source_glb_path": str(src_glb),
        "output_glb_path": str(out_glb),
        "output_blend_path": str(out_blend),
        "asset_name": asset_name,
        "candidates": [c.model_dump(mode="json") for c in detection.candidates],
        "triangle_budgets": budgets,
        "texture_library_dir": str(tex_lib_dir),
        "reconstruction_profile": reconstruction_profile,
        "harmonized_textures_dir": harmonized_dir,
        "gem_variant": gem_variant,
    }

    if detection.detected_archetype == "wheeled_vehicle":
        bl_res = bridge.execute_tool("reconstruct_wheeled_assembly", params_common, timeout=360.0)
    elif detection.detected_archetype == "multi_deck_workbench":
        bl_res = bridge.execute_tool("reconstruct_workbench_assembly", params_common, timeout=360.0)
    elif detection.detected_archetype == "elongated_weapon":
        bl_res = bridge.execute_tool("reconstruct_weapon_assembly", params_common, timeout=360.0)
    else:
        bl_res = bridge.execute_tool("reconstruct_stacked_prop_assembly", params_common, timeout=360.0)

    _emit("Validating spatial alignment & visual fidelity…", 0.78)
    from forge3d.components.fidelity_validator import evaluate_modular_fidelity

    fidelity_rep = evaluate_modular_fidelity(
        src_glb,
        out_glb,
        reconstruction_profile=reconstruction_profile,
        blender_report=bl_res,
        target_triangle_budget=target_triangles,
    )

    companion = {
        "schema_version": 2,
        "asset_name": asset_name,
        "asset_category": asset_category.value,
        "generation_mode": generation_mode,
        "reconstruction_profile": reconstruction_profile,
        "detected_archetype": detection.detected_archetype,
        "source_glb_path": str(src_glb),
        "source_sha256": compute_file_sha256(src_glb),
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "original_triangles": int(bl_res.get("original_triangles", fidelity_rep.original_triangles)),
        "preserved_original_triangles": int(bl_res.get("preserved_original_triangles", fidelity_rep.preserved_original_triangles)),
        "geometry_retention_pct": float(bl_res.get("geometry_retention_pct", fidelity_rep.geometry_retention_pct)),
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
                "reconstruction_strategy": c.reconstruction_strategy,
                "strategy_justification": c.strategy_justification,
                "texture_preservation_mode": c.texture_preservation_mode,
                "articulation": c.articulation.model_dump(mode="json"),
                "material_profile": c.material_profile.model_dump(mode="json"),
                "triangle_budget": budgets.get(c.candidate_key, 0),
                "evidence": c.evidence,
            }
            for c in detection.candidates
        ],
        "blender_report": bl_res,
        "fidelity_validation": fidelity_rep.model_dump(mode="json"),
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

    # Non-destructive fidelity rollback guard (never sacrifice a high-quality original!)
    if reconstruction_profile == "fidelity_hybrid" and fidelity_rep.should_rollback:
        logger.warning(
            "Fidelity regression detected on %s (%s); preserving original master GLB.",
            asset_name,
            fidelity_rep.regression_reasons,
        )
        return {
            "ok": False,
            "skipped_modular": True,
            "rolled_back_for_fidelity": True,
            "reconstruction_profile": reconstruction_profile,
            "reason": "; ".join(fidelity_rep.regression_reasons),
            "fidelity_validation": fidelity_rep.model_dump(mode="json"),
            "detection_report": detection.model_dump(mode="json"),
            "detection_report_path": str(det_path),
            "spatial_validation": val,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }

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
        "ok": bool(val.get("ok")) and (fidelity_rep.status != "regression_detected"),
        "skipped_modular": False,
        "reconstruction_profile": reconstruction_profile,
        "detected_archetype": detection.detected_archetype,
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "companion_metadata_path": str(companion_path),
        "detection_report_path": str(det_path),
        "detection_report": detection.model_dump(mode="json"),
        "blender_report": bl_res,
        "spatial_validation": val,
        "fidelity_validation": fidelity_rep.model_dump(mode="json"),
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
            reconstruction_strategy=cand.reconstruction_strategy,
            strategy_justification=cand.strategy_justification,
            geometry_retention_pct=cand.geometry_retention_pct,
            texture_preservation_mode=cand.texture_preservation_mode,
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


def reconstruct_single_component_independent_ai(
    project: ProjectManager,
    graph: AssemblyGraph,
    component_id: str,
    *,
    backend: Any,
    model_entry: Any,
    models_dir: Path,
    gpu_manager: Any | None = None,
    region_aabb_blender: tuple[list[float], list[float]] | None = None,
    full_asset_aabb_blender: tuple[list[float], list[float]] | None = None,
    octree_resolution: int = 380,
    num_inference_steps: int = 35,
    guidance_scale: float = 5.5,
    seed: int = 42,
    auto_crop_if_missing: bool = True,
    cancel_event: Any | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run a genuine independent 4-view Hunyuan3D-2mv AI reconstruction for one component.

    Uses dedicated component references when attached; falls back to auto-cropping from full
    asset references with an explicit honesty warning whenever crop resolution is limited.
    Preserves `previous_mesh_rel_path` so the user can safely roll back at any time.
    """
    from forge3d.components.regional_generator import ComponentGenerationParams, generate_component_candidates
    from forge3d.components.regional_refs import auto_crop_component_references, resolve_effective_component_references

    t0 = time.perf_counter()
    mgr = ComponentWorkspaceManager(project)
    node = graph.nodes[component_id]

    warnings: list[str] = []
    if auto_crop_if_missing and not node.references and region_aabb_blender and full_asset_aabb_blender:
        if progress_cb:
            progress_cb(f"Auto-cropping component references for {node.name}…", 0.08)
        auto_crop_component_references(
            mgr,
            graph,
            component_id,
            region_aabb_blender,
            full_asset_aabb_blender,
        )
        warnings.append(
            "Using auto-cropped views from full-asset references; cropping cannot invent detail absent in the original image."
        )

    eff_refs, _prov_summary = resolve_effective_component_references(node)
    used_slots = sorted(eff_refs.keys())
    if not eff_refs:
        raise ValueError(f"No dedicated or auto-cropped references available for component '{node.name}'.")
    low_res_slots = [
        f"{slot}({it.native_width}x{it.native_height})"
        for slot, it in eff_refs.items()
        if max(it.native_width, it.native_height) < 384
    ]
    if low_res_slots:
        warnings.append(
            f"Low-resolution component reference(s): {', '.join(low_res_slots)}. "
            "Supply dedicated high-resolution close-up references for sharper AI reconstruction."
        )

    # Save rollback pointer before generating replacement candidate
    if node.active_mesh_rel_path and not node.previous_mesh_rel_path:
        node.previous_mesh_rel_path = node.active_mesh_rel_path

    # Native Hunyuan3D-2mv supports up to 4 canonical views; choose multiview if >=2 views exist
    input_mode = "multiview" if len(eff_refs) >= 2 else "single"
    params = ComponentGenerationParams(
        input_mode=input_mode,  # type: ignore[arg-type]
        octree_resolution=int(octree_resolution),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        seed=int(seed),
        candidate_count=1,
        auto_unload_model=True,
    )

    if progress_cb:
        progress_cb(f"Generating independent AI geometry for {node.name} ({input_mode}, {used_slots})…", 0.25)

    cands = generate_component_candidates(
        mgr,
        graph,
        component_id,
        backend=backend,
        model_entry=model_entry,
        models_dir=Path(models_dir),
        params=params,
        gpu_manager=gpu_manager,
        cancel_event=cancel_event,
        event_cb=(lambda ev: progress_cb(str(ev.get("message", "")), 0.55)) if progress_cb else None,
    )
    if not cands:
        raise RuntimeError(f"Independent AI generation returned zero candidates for {node.name}.")

    cand = cands[0]
    node.reconstruction_strategy = "independent_ai"
    node.generation_method = "ai_regional_4view"
    node.strategy_justification = (
        f"Independent {input_mode} Hunyuan3D-2mv reconstruction from views={used_slots} "
        f"(provenance: {cand.reference_provenance_summary})."
    )
    node.active_candidate_id = cand.candidate_id
    if cand.working_mesh_rel_path:
        node.active_mesh_rel_path = cand.working_mesh_rel_path
        node.active_sha256 = cand.working_sha256
    mgr.save_assembly(graph)

    return {
        "ok": True,
        "component_id": component_id,
        "component_name": node.name,
        "candidate_id": cand.candidate_id,
        "raw_mesh_path": str(project.root_dir / cand.raw_mesh_rel_path),
        "working_mesh_path": str(project.root_dir / cand.working_mesh_rel_path) if cand.working_mesh_rel_path else "",
        "vertex_count": cand.vertex_count,
        "triangle_count": cand.triangle_count,
        "views_used": used_slots,
        "provenance_summary": cand.reference_provenance_summary,
        "warnings": warnings,
        "peak_vram_mb": cand.peak_vram_mb,
        "duration_seconds": round(time.perf_counter() - t0, 2),
    }
