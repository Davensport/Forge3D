"""Production Autonomous Component-First orchestrator connecting:
  1. Local Object Understanding (Qwen3-VL-8B via LlamaCppVisionBackend + 3D scaffold CV)
  2. Depth-aware Semantic Segmentation & Hole-Preserving Isolated Reference Preparation
  3. Recursive Hierarchical Decomposition (`basic`/`functional`/`detailed`/`maximum`)
  4. Strategy Selection & Assembly-Wide Unique vs Rendered Triangle Budget Allocation
  5. Master-Harmonized 2K PBR Textures (derived from scaffold GLB + refs)
  6. True Hierarchical Blender 5.2 Assembly Construction + Empty Parent Checkpoint
  7. Mechanical & Visual Fidelity Validation (`validate_wheel_assembly_mechanics`, clean parent)
  8. Full Recursive `AssemblyGraph` persistence for live Desktop Components tab inspection.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from forge3d.blender.bridge import BlenderBridge
from forge3d.components.assembly_graph import ComponentWorkspaceManager
from forge3d.components.decomposition import flatten_hierarchy
from forge3d.components.fidelity_texturing import generate_harmonized_component_textures
from forge3d.components.fidelity_validator import evaluate_modular_fidelity
from forge3d.components.mechanical_validator import (
    validate_empty_cart_body_clean,
    validate_empty_workbench_clean,
    validate_wheel_assembly_mechanics,
)
from forge3d.components.object_analyzer import analyze_object_for_component_first
from forge3d.components.schemas import (
    AssemblyGraph,
    AttachmentSocket,
    ComponentDetectionReport,
    ComponentHierarchySpec,
    ComponentNode,
    ConstructionDetailLevel,
    ObjectUnderstandingPlan,
    QualityPriority,
    SegmentedMaskInfo,
    Transform3D,
)
from forge3d.components.segmentation import segment_components_in_references
from forge3d.components.spatial_validator import validate_modular_assembly, write_companion_metadata
from forge3d.core.models import AssetCategory, new_id, utc_now_iso
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


def _collect_refs(project: ProjectManager | None) -> dict[str, Path]:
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


def _inspect_glb_node_ownership(glb_path: Path) -> list[dict[str, Any]]:
    """Read actual per-node vertices, triangles, datablock & Blender Z-up bounds from a GLB."""
    import struct

    if not glb_path.exists() or glb_path.suffix.lower() != ".glb":
        return []
    try:
        data = glb_path.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            return []
        clen, ctype = struct.unpack_from("<II", data, 12)
        if ctype != 0x4E4F534A:
            return []
        gltf = json.loads(data[20 : 20 + clen].decode("utf-8"))
        accessors = gltf.get("accessors") or []
        meshes = gltf.get("meshes") or []
        out: list[dict[str, Any]] = []
        for n in gltf.get("nodes") or []:
            if "mesh" not in n or n["mesh"] is None:
                continue
            m = meshes[int(n["mesh"])]
            verts = 0
            tris = 0
            gmin = [float("inf"), float("inf"), float("inf")]
            gmax = [float("-inf"), float("-inf"), float("-inf")]
            for pr in m.get("primitives") or []:
                pa_idx = (pr.get("attributes") or {}).get("POSITION")
                if pa_idx is not None:
                    pa = accessors[int(pa_idx)]
                    verts += int(pa.get("count", 0))
                    if "min" in pa and "max" in pa:
                        # glTF Y-up (x, y, z) -> Blender Z-up (x, -z, y)
                        mn, mx = pa["min"], pa["max"]
                        bmn = [mn[0], -mx[2], mn[1]]
                        bmx = [mx[0], -mn[2], mx[1]]
                        for k in range(3):
                            gmin[k] = min(gmin[k], bmn[k])
                            gmax[k] = max(gmax[k], bmx[k])
                if "indices" in pr:
                    ia = accessors[int(pr["indices"])]
                    tris += int(ia.get("count", 0)) // 3
                elif pa_idx is not None:
                    tris += int(accessors[int(pa_idx)].get("count", 0)) // 3
            has_b = all(abs(x) < 1e30 for x in gmin + gmax)
            out.append({
                "node_name": str(n.get("name") or ""),
                "mesh_datablock_name": str(m.get("name") or ""),
                "vertex_count": verts,
                "triangle_count": tris,
                "bounds_min_blender": [round(float(x), 5) for x in gmin] if has_b else [],
                "bounds_max_blender": [round(float(x), 5) for x in gmax] if has_b else [],
            })
        return out
    except Exception as exc:
        logger.debug("GLB node ownership inspection skipped: %s", exc)
        return []


def _build_recursive_assembly_graph(
    project: ProjectManager,
    *,
    asset_name: str,
    asset_category: AssetCategory,
    source_glb: Path,
    assembled_glb: Path,
    detection: ComponentDetectionReport,
    plan: ObjectUnderstandingPlan,
    seg_map: dict[str, list[SegmentedMaskInfo]],
    mech_map: dict[str, Any],
) -> AssemblyGraph:
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(project.root_dir.resolve()))
        except ValueError:
            return str(p.resolve())

    src_sha = compute_file_sha256(source_glb) if source_glb.exists() else ""
    asm_sha = compute_file_sha256(assembled_glb) if assembled_glb.exists() else ""
    glb_nodes_meta = _inspect_glb_node_ownership(assembled_glb)
    glb_node_names_all = [x["node_name"] for x in glb_nodes_meta if x.get("node_name")]
    meta_by_name = {x["node_name"]: x for x in glb_nodes_meta if x.get("node_name")}

    graph = AssemblyGraph(
        assembly_id=new_id("asm"),
        name=asset_name,
        asset_category=asset_category.value,
        original_source_rel_path=_rel(source_glb),
        original_source_sha256=src_sha,
        assembled_master_rel_path=_rel(assembled_glb),
        assembled_master_sha256=asm_sha,
        generation_mode="autonomous_component_first",
        detection_report=detection,
    )

    key_to_cid: dict[str, str] = {}
    flat = flatten_hierarchy(plan.root_components)
    for spec in flat:
        key_to_cid[spec.key] = new_id("comp")

    root_cid = key_to_cid[plan.root_components[0].key] if plan.root_components else ""
    graph.root_component_id = root_cid

    for spec in flat:
        cid = key_to_cid[spec.key]
        parent_cid = key_to_cid.get(spec.parent_key) if spec.parent_key else None
        is_root = cid == root_cid
        sock_id: str | None = None
        if not is_root and parent_cid and spec.depth == 1:
            sock = AttachmentSocket(
                socket_id=new_id("sock"),
                owner_component_id=parent_cid,
                name=spec.key,
                local_transform=Transform3D(position=list(spec.articulation.pivot_blender)),
                interface_normal=list(spec.articulation.axis_blender),
                compatibility_tags=[spec.role_tag, spec.strategy],
                attachment_mode="rigid_socket",
                notes=spec.articulation.companion_notes,
            )
            graph.sockets[sock.socket_id] = sock
            sock_id = sock.socket_id

        masks = seg_map.get(spec.key) or []
        node = ComponentNode(
            component_id=cid,
            name=spec.name,
            role_tag=spec.role_tag,
            parent_component_id=parent_cid,
            attached_socket_id=sock_id,
            assembly_mode="root" if is_root else "rigid_socket",
            source_type="procedural" if spec.strategy in ("parametric_component", "procedural_precision", "instanced_repetition") else "extracted",
            active_mesh_rel_path=_rel(assembled_glb),
            active_sha256=asm_sha,
            local_transform=Transform3D(position=list(spec.articulation.pivot_blender)),
            attached=True,
            assembly_state="assembled",
            status="fitted",
            reconstruction_strategy=(
                "procedural_precision" if spec.strategy in ("parametric_component", "procedural_precision", "instanced_repetition")
                else ("hybrid_reconstruct" if spec.strategy == "hybrid_ai_procedural" else "extract_and_repair")
            ),
            strategy_justification=spec.strategy_reason,
            alternative_strategy=spec.alternative_strategy,
            fallback_history=list(spec.fallback_history),
            identification_provenance=spec.provenance,
            confidence_score=spec.confidence,
            articulation=spec.articulation,
            material_profile=spec.material_profile,
            triangle_budget_allocated=spec.triangle_budget,
            modeled_geometry=spec.modeled_geometry,
            dimensions_blender=spec.dimensions_est,
            dimensions_inferred=spec.dimensions_is_inferred,
            segmented_masks=masks,
            shared_definition_id=spec.instance_group,
            mechanical_validation=mech_map.get(spec.key),
            notes="; ".join(spec.reference_evidence[:3]),
        )
        graph.nodes[cid] = node

    # Populate exact GLB node ownership, vertex/triangle counts, and bounds on every ComponentNode
    bl_node_map = (mech_map.get("__node_map__") or {}) if isinstance(mech_map, dict) else {}
    if bl_node_map:
        for spec, cid in ((s, key_to_cid[s.key]) for s in flat):
            info = bl_node_map.get(spec.key)
            if not isinstance(info, dict):
                continue
            node = graph.nodes[cid]
            node.glb_node_names = [str(x) for x in (info.get("glb_node_names") or []) if x]
            node.mesh_datablock_name = str(info.get("mesh_datablock_name") or "")
            node.vertex_count = int(info.get("vertex_count") or 0)
            node.triangle_count = int(info.get("triangle_count") or 0)
            if info.get("bounds_min_blender"):
                node.bounds_min_blender = [float(x) for x in info["bounds_min_blender"]]
            if info.get("bounds_max_blender"):
                node.bounds_max_blender = [float(x) for x in info["bounds_max_blender"]]
            iso_p_str = str(info.get("isolated_glb_path") or "")
            if iso_p_str:
                node.isolated_mesh_rel_path = _rel(Path(iso_p_str))
    elif glb_node_names_all:
        from forge3d.components.assembly_graph import resolve_component_glb_nodes

        for cid, node in graph.nodes.items():
            owned = sorted(resolve_component_glb_nodes(graph, cid, glb_node_names_all, include_descendants=False))
            if owned:
                node.glb_node_names = owned
                node.vertex_count = sum(int(meta_by_name[n]["vertex_count"]) for n in owned if n in meta_by_name)
                node.triangle_count = sum(int(meta_by_name[n]["triangle_count"]) for n in owned if n in meta_by_name)
                node.mesh_datablock_name = str(meta_by_name[owned[0]]["mesh_datablock_name"])
                bmins = [meta_by_name[n]["bounds_min_blender"] for n in owned if meta_by_name[n].get("bounds_min_blender")]
                bmaxs = [meta_by_name[n]["bounds_max_blender"] for n in owned if meta_by_name[n].get("bounds_max_blender")]
                if bmins and bmaxs:
                    node.bounds_min_blender = [round(min(b[k] for b in bmins), 5) for k in range(3)]
                    node.bounds_max_blender = [round(max(b[k] for b in bmaxs), 5) for k in range(3)]

    return graph


def run_autonomous_component_first(
    bridge: BlenderBridge,
    scaffold_glb_path: str | Path,
    output_dir: str | Path,
    *,
    asset_name: str,
    asset_category: AssetCategory = AssetCategory.PROP,
    construction_detail: ConstructionDetailLevel = "detailed",
    quality_priority: QualityPriority = "balanced",
    reconstruction_mode: str = "fidelity_first_hybrid",
    target_triangles: int = 70000,
    texture_resolution: int = 2048,
    enable_vlm: bool = True,
    enable_segmentation: bool = True,
    enable_material_harmonization: bool = True,
    vlm_parsed_override: dict[str, Any] | None = None,
    models_dir: Path | None = None,
    llama_server_path: str | Path = "",
    gpu_manager: GpuResourceManager | None = None,
    reference_paths: dict[str, Path] | None = None,
    project: ProjectManager | None = None,
    user_overrides: list[dict[str, Any]] | None = None,
    detail_overrides_by_key: dict[str, ConstructionDetailLevel] | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Execute full Autonomous Component-First workflow on any asset."""
    t0 = time.perf_counter()
    src_glb = Path(scaffold_glb_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = reference_paths if reference_paths is not None else _collect_refs(project)

    def _emit(msg: str, frac: float) -> None:
        if progress_cb:
            progress_cb(msg, frac)

    # 1. Local Object Understanding (Qwen3-VL-8B + 3D scaffold CV + recursive decomposition + budget)
    _emit("Analyzing object structure, hierarchy & construction strategies…", 0.12)
    detection, plan = analyze_object_for_component_first(
        src_glb,
        refs,
        asset_category=asset_category,
        construction_detail=construction_detail,
        target_triangles=target_triangles,
        texture_resolution=texture_resolution,
        quality_priority=quality_priority,
        enable_vlm=enable_vlm,
        vlm_parsed_override=vlm_parsed_override,
        models_dir=models_dir,
        llama_server_path=llama_server_path,
        gpu_manager=gpu_manager,
        user_overrides=user_overrides,
        detail_overrides_by_key=detail_overrides_by_key,
    )
    (out_dir / "understanding_plan.json").write_text(json.dumps(plan.model_dump(mode="json"), indent=2), encoding="utf-8")
    (out_dir / "component_detection_report.json").write_text(json.dumps(detection.model_dump(mode="json"), indent=2), encoding="utf-8")

    # 2. Depth-Aware Semantic Segmentation & Isolated Reference Preparation
    seg_map: dict[str, list[SegmentedMaskInfo]] = {}
    seg_manifest_path = ""
    if enable_segmentation and refs:
        _emit("Rendering orthographic depth buffers & segmenting component masks…", 0.28)
        cond_dir = out_dir / "seg_ortho_cond"
        cond_dir.mkdir(parents=True, exist_ok=True)
        seg_views = [v for v in ("front", "back", "left", "right", "top", "bottom") if v in refs]
        if seg_views:
            try:
                bridge.execute_tool(
                    "render_projection_views",
                    {
                        "glb_path": str(src_glb),
                        "output_dir": str(cond_dir),
                        "views": seg_views,
                        "resolution": 512,
                        "padding_factor": 1.12,
                        "include_pos_normal_maps": False,
                    },
                    timeout=180.0,
                )
                seg_map = segment_components_in_references(
                    src_glb,
                    cond_dir / "cameras.json",
                    refs,
                    detection.candidates,
                    out_dir / "segmented_refs",
                    max_output_res=512,
                    run_grabcut=True,
                )
                seg_manifest_path = str(out_dir / "segmented_refs" / "segmentation_manifest.json")
            except Exception as exc:
                logger.warning("Semantic segmentation step skipped due to error: %s", exc)
                plan.warnings.append(f"Segmentation fallback: {exc}")

    # 3. Master-Harmonized 2K PBR Texture Synthesis
    tex_dir = out_dir / "harmonized_textures"
    if enable_material_harmonization:
        _emit(f"Harmonizing {min(2048, int(texture_resolution))}px PBR material palette with master…", 0.48)
        generate_harmonized_component_textures(
            src_glb,
            tex_dir,
            reference_paths=refs,
            resolution=min(2048, max(512, int(texture_resolution))),
        )
    else:
        from forge3d.components.modular_textures import ensure_modular_texture_library

        ensure_modular_texture_library(tex_dir, resolution=512)

    # 4. Hierarchical Blender 5.2 Assembly Construction + Empty Parent Checkpoint
    out_glb = out_dir / f"{asset_name}_component_first.glb"
    out_blend = out_dir / f"{asset_name}_component_first.blend"
    empty_glb = out_dir / f"{asset_name}_empty_parent.glb"

    # Preserve compact/unfamiliar non-frame props intact across ALL detail tiers when no manual override is given
    # (prevents destructive Z-slicing or hallucinated brackets on chests, sculptures, figurines, anvils, etc.).
    if detection.detected_archetype == "compact_static_prop" and not user_overrides:
        import shutil
        from forge3d.inspection.d13_validator import run_d13_asset_validation

        _emit("Preserving non-frame / compact asset PBR master intact (no destructive split needed)…", 0.80)
        shutil.copy2(src_glb, out_glb)
        bl_res = {
            "skipped_split": True,
            "reason": "Asset preserved intact (no matching specialized/structural assembly preconditions).",
            "mesh_object_count": 1,
            "reconstruction_profile": "preserved_universal_pbr",
        }
        fidelity_rep = evaluate_modular_fidelity(
            src_glb, out_glb, reconstruction_profile="fidelity_hybrid",
            blender_report=bl_res, target_triangle_budget=target_triangles,
        )
        d13_val = run_d13_asset_validation(
            out_glb,
            expected_min_texture_res=min(1024, int(texture_resolution)),
        )
        return {
            "ok": True,
            "skipped_split": True,
            "detected_archetype": detection.detected_archetype,
            "modular_glb_path": str(out_glb),
            "editable_blend_path": "",
            "empty_parent_glb_path": "",
            "segmentation_manifest_path": seg_manifest_path,
            "companion_metadata_path": "",
            "understanding_plan": plan.model_dump(mode="json"),
            "detection_report": detection.model_dump(mode="json"),
            "blender_report": bl_res,
            "spatial_validation": {"ok": True, "mesh_node_count": 1},
            "fidelity_validation": fidelity_rep.model_dump(mode="json"),
            "d13_validation": d13_val.model_dump(mode="json"),
            "mechanical_validation": {"passed": True, "reports": {}},
            "assembly_id": "",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }

    _emit(f"Building {detection.detected_archetype.replace('_', ' ')} ({construction_detail}) hierarchy in Blender 5.2…", 0.62)

    isolated_dir = out_dir / "isolated_components"
    if detection.detected_archetype == "universal_semantic_assembly" and plan.universal_components:
        bl_res = bridge.execute_tool(
            "reconstruct_universal_component_assembly",
            {
                "source_glb_path": str(src_glb),
                "output_glb_path": str(out_glb),
                "output_blend_path": str(out_blend),
                "asset_name": asset_name,
                "universal_components": [c.model_dump(mode="json") for c in plan.universal_components],
                "linked_motion_drivers": [d.model_dump(mode="json") for d in plan.linked_motion_drivers],
                "texture_library_dir": str(tex_dir),
                "detail_level": construction_detail,
                "reconstruction_mode": str(reconstruction_mode or "fidelity_first_hybrid"),
                "empty_parent_glb_path": str(empty_glb),
                "isolated_components_dir": str(isolated_dir),
            },
            timeout=360.0,
        )
    else:
        bl_res = bridge.execute_tool(
            "reconstruct_component_first_assembly",
            {
                "archetype": detection.detected_archetype,
                "source_glb_path": str(src_glb),
                "output_glb_path": str(out_glb),
                "output_blend_path": str(out_blend),
                "asset_name": asset_name,
                "candidates": [c.model_dump(mode="json") for c in detection.candidates],
                "texture_library_dir": str(tex_dir),
                "detail_level": construction_detail,
                "empty_parent_glb_path": str(empty_glb),
            },
            timeout=360.0,
        )

    # 5. Mechanical & Empty-Parent Validation
    _emit("Validating mechanical precision, clearances & clean parent surfaces…", 0.84)
    mech_results: dict[str, Any] = {}
    mech_overall_ok = True
    if detection.detected_archetype == "wheeled_vehicle":
        sp_exp = int(bl_res.get("spoke_count", 8))
        wl_m = validate_wheel_assembly_mechanics(out_glb, expected_spoke_count=sp_exp, side_token="Wheel_Left", body_token="CargoBody")
        wr_m = validate_wheel_assembly_mechanics(out_glb, expected_spoke_count=sp_exp, side_token="Wheel_Right", body_token="CargoBody")
        mech_results["wheel_left"] = wl_m
        mech_results["wheel_right"] = wr_m
        if empty_glb.exists():
            ec = validate_empty_cart_body_clean(
                empty_glb,
                expected_wall_half_x=float(bl_res.get("actual_body_cut_x", 0.55)),
                axle_y=float(bl_res.get("axle_y", 0.0)),
                axle_z=float(bl_res.get("axle_z", 0.40)),
                wheel_radius=float(bl_res.get("wheel_radius", 0.40)),
            )
            mech_results["empty_cargo_body"] = ec
        mech_overall_ok = all(r.passed for r in mech_results.values())
    elif detection.detected_archetype == "multi_deck_workbench" and empty_glb.exists():
        ew = validate_empty_workbench_clean(
            empty_glb,
            main_deck_z=float(bl_res.get("main_deck_z", 0.5)),
            upper_deck_z=float(bl_res.get("upper_deck_z", 0.8)),
        )
        mech_results["empty_workbench"] = ew
        mech_overall_ok = ew.passed

    fidelity_rep = evaluate_modular_fidelity(
        src_glb,
        out_glb,
        reconstruction_profile="fidelity_hybrid",
        blender_report=bl_res,
        target_triangle_budget=target_triangles,
    )

    companion_path = out_dir / f"{asset_name}_component_first.forge3d_modular.json"
    companion = {
        "schema_version": 3,
        "asset_name": asset_name,
        "asset_category": asset_category.value,
        "generation_mode": "autonomous_component_first",
        "construction_detail": construction_detail,
        "detected_archetype": detection.detected_archetype,
        "source_glb_path": str(src_glb),
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "empty_parent_glb_path": str(empty_glb) if empty_glb.exists() else "",
        "segmentation_manifest_path": seg_manifest_path,
        "understanding_plan": plan.model_dump(mode="json"),
        "blender_report": bl_res,
        "mechanical_validation": {k: v.model_dump(mode="json") for k, v in mech_results.items()},
        "fidelity_validation": fidelity_rep.model_dump(mode="json"),
        "d12_attribution": plan.d12_attribution,
        "created_at": utc_now_iso(),
    }
    from forge3d.inspection.d13_validator import run_d13_asset_validation

    d13_val = run_d13_asset_validation(
        out_glb,
        empty_parent_glb_path=empty_glb if empty_glb.exists() else None,
        expected_min_components=max(1, len(plan.universal_components)) if plan.universal_components else 1,
        expected_min_texture_res=min(1024, int(texture_resolution)),
    )
    companion["d13_validation"] = d13_val.model_dump(mode="json")
    write_companion_metadata(companion_path, companion)
    val = validate_modular_assembly(out_glb, companion_meta=companion, target_triangle_budget=target_triangles)
    companion["spatial_validation"] = val
    write_companion_metadata(companion_path, companion)

    # 6. Persist full recursive AssemblyGraph into project so Components tab expands immediately!
    assembly_id = ""
    if project is not None:
        mech_for_graph = dict(mech_results)
        if isinstance(bl_res.get("node_map"), dict) and bl_res["node_map"]:
            mech_for_graph["__node_map__"] = bl_res["node_map"]
        graph = _build_recursive_assembly_graph(
            project,
            asset_name=asset_name,
            asset_category=asset_category,
            source_glb=src_glb,
            assembled_glb=out_glb,
            detection=detection,
            plan=plan,
            seg_map=seg_map,
            mech_map=mech_for_graph,
        )
        ComponentWorkspaceManager(project).save_assembly(graph)
        assembly_id = graph.assembly_id

    _emit("Autonomous Component-First assembly complete.", 1.0)
    return {
        "ok": bool(mech_overall_ok) and (fidelity_rep.status != "regression_detected"),
        "detected_archetype": detection.detected_archetype,
        "modular_glb_path": str(out_glb),
        "editable_blend_path": str(out_blend),
        "empty_parent_glb_path": str(empty_glb) if empty_glb.exists() else "",
        "segmentation_manifest_path": seg_manifest_path,
        "companion_metadata_path": str(companion_path),
        "understanding_plan": plan.model_dump(mode="json"),
        "detection_report": detection.model_dump(mode="json"),
        "blender_report": bl_res,
        "spatial_validation": val,
        "fidelity_validation": fidelity_rep.model_dump(mode="json"),
        "d13_validation": d13_val.model_dump(mode="json"),
        "mechanical_validation": {
            "passed": mech_overall_ok,
            "reports": {k: v.model_dump(mode="json") for k, v in mech_results.items()},
        },
        "assembly_id": assembly_id,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
