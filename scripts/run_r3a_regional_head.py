"""Milestone R3-A: Controlled high-detail regional Drake head reconstruction (zero master mutation).

Works strictly inside `H:\\Forge3D\\Projects\\Drake_C2_Master\\r3a_v01\\`.
Never mutates `asm_4c9feac5cf8d.json`, `asm_4c9feac5cf8d_assembled_master.glb`,
`drake_70k_uv.glb`, V1/V3/V5, or any prior milestone export.

Controlled 3-run matrix using existing installed `tencent/Hunyuan3D-2mv`:
  - R1 (`s108_r512_b15`): same seed=108/steps=40/guidance=5.5/border=0.15 as C2 (380^3), upgraded to octree=512
  - R2 (`s108_r512_b07_g65`): tighter DINOv2 framing (border=0.07), steps=50, guidance=6.5, octree=512
  - R3 (`s2026_r512_b07_g65`): alternate seed=2026, border=0.07, steps=50, guidance=6.5, octree=512

Tests local FlashVDM volume decoder on R1 first (zero downloads); falls back cleanly to VanillaVolumeDecoder
if incompatible or degraded. Records real GPU VRAM, Windows commit charge, worker RSS, and post-unload memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("FORGE3D_CONFIG_DIR", tempfile.mkdtemp(prefix="forge3d_r3a_head_"))

from forge3d.blender.bridge import BlenderBridge
from forge3d.blender.detector import detect_blender_installations
from forge3d.components.assembly_graph import ComponentWorkspaceManager
from forge3d.components.assembly_ops import AssemblyService
from forge3d.components.regional_generator import ComponentGenerationParams, generate_component_candidates
from forge3d.components.regional_pipeline import (
    evaluate_regional_geometry_untextured,
    generate_region_budget_proxy,
    invalidate_downstream_caches_on_replacement,
)
from forge3d.components.regional_refs import assign_dedicated_component_references
from forge3d.components.schemas import (
    AnatomicalRiggingReadiness,
    AssemblyGraph,
    AttachmentSocket,
    CandidatePrepSpec,
    ComponentNode,
    FitTransformSpec,
    RegionCutSpec,
    RegionalGeometryBudget,
    SeamIntegrationSpec,
    Transform3D,
)
from forge3d.core.models import AssetCategory, BlenderMode
from forge3d.generation.backends.hy3dgen_backend import Hunyuan3DLocalBackend
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.hardware.memory_telemetry import MemoryPeakTracker, capture_system_memory_snapshot
from forge3d.models.catalog import get_model_entry
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

DRAKE_PROJ = Path(r"H:\Forge3D\Projects\Drake_C2_Master")
MODELS_DIR = Path(r"H:\Forge3D\Models")
R3A_ROOT = DRAKE_PROJ / "r3a_v01"
GEN_DIR = R3A_ROOT / "candidates"
DERIVED_ASM_DIR = R3A_ROOT / "derived_assembly"
PROXY_DIR = R3A_ROOT / "proxies"


def _copy_dedicated_head_refs() -> dict[str, Path]:
    ref_dir = DRAKE_PROJ / r"components\comp_d7339e554c7d\refs\dedicated"
    slots = {
        "front": ref_dir / "Drake_Front.png",
        "back": ref_dir / "Drake_Back.png",
        "left": ref_dir / "Drake_Left.png",
        "right": ref_dir / "Drake_Right.png",
    }
    for k, p in slots.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing dedicated Drake head ref '{k}': {p}")
    return slots


def _make_scratch_project_with_head(scratch_root: Path, ded_refs: dict[str, Path]) -> tuple[ComponentWorkspaceManager, AssemblyGraph, str]:
    if scratch_root.exists():
        shutil.rmtree(scratch_root, ignore_errors=True)
    proj = ProjectManager.create(scratch_root, name="DrakeHeadR3A", asset_category=AssetCategory.CREATURE)
    mgr = ComponentWorkspaceManager(proj)
    graph = mgr.init_or_load_assembly(name="DrakeHeadR3A")
    head_node = ComponentNode(
        name="Drake Head R3A",
        role_tag="head",
        parent_component_id=graph.root_component_id,
        assembly_mode="seam_merge",
        source_type="extracted",
        region_strategy="organic_anatomy",
        region_provenance="project_metadata",
        geometry_budget=RegionalGeometryBudget(target_triangles=38000, priority_weight=2.8),
        rigging_readiness=AnatomicalRiggingReadiness(
            socket_cavity_required=True,
            articulation_type="jaw",
            blendshape_capable_topology_required=True,
            rig_bone_hint="head",
            planned_subcomponents=["left_eye", "right_eye", "upper_eyelids", "lower_eyelids", "jaw", "teeth", "tongue"],
            current_readiness_status="not_ready",
            notes="R3-A foundation only; sockets/eyelids/jaw scheduled for R3-B.",
        ),
    )
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)
    assign_dedicated_component_references(mgr, graph, head_node.component_id, ded_refs)
    return mgr, graph, head_node.component_id


def run_generation_matrix(*, try_flashvdm_first: bool = True) -> dict[str, Any]:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    ded_refs = _copy_dedicated_head_refs()
    entry = get_model_entry("hunyuan3d-2mv")
    if entry is None:
        raise RuntimeError("hunyuan3d-2mv entry missing from catalog")
    gpu_mgr = GpuResourceManager(reserve_mb=1536)

    specs = [
        {"tag": "R1_s108_r512_b15", "seed": 108, "steps": 40, "guidance": 5.5, "octree": 512, "border": 0.15, "flashvdm": try_flashvdm_first},
        {"tag": "R2_s108_r512_b07_g65", "seed": 108, "steps": 50, "guidance": 6.5, "octree": 512, "border": 0.07, "flashvdm": try_flashvdm_first},
        {"tag": "R3_s2026_r512_b07_g65", "seed": 2026, "steps": 50, "guidance": 6.5, "octree": 512, "border": 0.07, "flashvdm": try_flashvdm_first},
    ]

    scratch_root = Path(tempfile.mkdtemp(prefix="forge3d_r3a_genproj_"))
    results: dict[str, Any] = {}
    pre_all = capture_system_memory_snapshot(include_pdh=True)
    backend = Hunyuan3DLocalBackend(Path(r"d:\Forge3D\.venv-ai\Scripts\python.exe"))
    try:
        mgr, graph, head_id = _make_scratch_project_with_head(scratch_root, ded_refs)
        for idx, sp in enumerate(specs):
            tag = sp["tag"]
            out_glb = GEN_DIR / f"{tag}.glb"
            out_meta = GEN_DIR / f"{tag}.meta.json"
            if out_glb.exists() and out_meta.exists():
                print(f"[R3-A Gen] Reusing cached {tag}: {out_glb}", flush=True)
                results[tag] = json.loads(out_meta.read_text(encoding="utf-8"))
                continue

            print(f"[R3-A Gen] Starting {tag} (seed={sp['seed']}, steps={sp['steps']}, cfg={sp['guidance']}, octree={sp['octree']}, border={sp['border']}, flashvdm={sp['flashvdm']})...", flush=True)
            t0 = time.perf_counter()
            tracker = MemoryPeakTracker(poll_interval_s=0.5, pdh_every_n=4)
            tracker.start()
            use_flash = bool(sp["flashvdm"])
            try:
                # Keep model loaded between R1..R3, unload cleanly after last run!
                params = ComponentGenerationParams(
                    input_mode="multiview",
                    octree_resolution=int(sp["octree"]),
                    num_inference_steps=int(sp["steps"]),
                    guidance_scale=float(sp["guidance"]),
                    seed=int(sp["seed"]),
                    candidate_count=1,
                    border_ratio=float(sp["border"]),
                    use_flashvdm_decoder=use_flash,
                    low_vram_offload=False,
                    auto_unload_model=(idx == len(specs) - 1),
                    num_chunks=12000,
                )
                cands = generate_component_candidates(
                    mgr,
                    graph,
                    head_id,
                    backend=backend,
                    model_entry=entry,
                    models_dir=MODELS_DIR,
                    params=params,
                    gpu_manager=gpu_mgr,
                )
                cand = cands[0]
                src_raw = Path(mgr.project.root_dir) / cand.raw_mesh_rel_path
                shutil.copy2(src_raw, out_glb)
                cand_meta_p = src_raw.with_suffix(".meta.json")
                cand_meta = json.loads(cand_meta_p.read_text(encoding="utf-8")) if cand_meta_p.exists() else {}
                mem_st = tracker.stop()
                rec = {
                    "tag": tag,
                    "glb_path": str(out_glb),
                    "glb_bytes": int(out_glb.stat().st_size),
                    "sha256": compute_file_sha256(out_glb),
                    "spec": sp,
                    "vertex_count": cand.vertex_count,
                    "triangle_count": cand.triangle_count,
                    "duration_seconds": cand.duration_seconds,
                    "inference_seconds": cand.inference_seconds,
                    "mesh_extraction_seconds": cand.mesh_extraction_seconds,
                    "load_seconds": cand_meta.get("load_seconds", 0.0),
                    "volume_decoder_used": cand_meta.get("volume_decoder_used", "vanilla"),
                    "peak_vram_mb": cand.peak_vram_mb,
                    "memory_peaks": mem_st["peaks"],
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                    "ok": True,
                }
                # Check if FlashVDM returned suspiciously degraded empty/tiny mesh
                if use_flash and rec["triangle_count"] < 200000:
                    print(f"[R3-A Gen] WARNING: {tag} FlashVDM produced only {rec['triangle_count']} tris; re-running with VanillaVolumeDecoder!", flush=True)
                    rec["flashvdm_degraded"] = True
                    out_glb.unlink(missing_ok=True)
                    sp_retry = dict(sp, flashvdm=False)
                    params.use_flashvdm_decoder = False
                    params.auto_unload_model = (idx == len(specs) - 1)
                    cands2 = generate_component_candidates(
                        mgr, graph, head_id, backend=backend, model_entry=entry, models_dir=MODELS_DIR, params=params, gpu_manager=gpu_mgr,
                    )
                    c2 = cands2[0]
                    sr2 = Path(mgr.project.root_dir) / c2.raw_mesh_rel_path
                    shutil.copy2(sr2, out_glb)
                    cm2 = json.loads(sr2.with_suffix(".meta.json").read_text(encoding="utf-8"))
                    rec.update({
                        "glb_bytes": int(out_glb.stat().st_size),
                        "sha256": compute_file_sha256(out_glb),
                        "spec": sp_retry,
                        "vertex_count": c2.vertex_count,
                        "triangle_count": c2.triangle_count,
                        "duration_seconds": c2.duration_seconds,
                        "inference_seconds": c2.inference_seconds,
                        "mesh_extraction_seconds": c2.mesh_extraction_seconds,
                        "volume_decoder_used": cm2.get("volume_decoder_used", "vanilla"),
                        "peak_vram_mb": c2.peak_vram_mb,
                    })
                out_meta.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                results[tag] = rec
                print(
                    f"[R3-A Gen] DONE {tag}: v={rec['vertex_count']:,} f={rec['triangle_count']:,} "
                    f"dec={rec['volume_decoder_used']} infer={rec['inference_seconds']}s mc={rec['mesh_extraction_seconds']}s "
                    f"peak_vram={rec['peak_vram_mb']} MiB commit_peak={rec['memory_peaks']['peak_commit_used_mb']} MiB",
                    flush=True,
                )
            except Exception as exc:
                mem_st = tracker.stop()
                err_rec = {
                    "tag": tag,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "spec": sp,
                    "memory_peaks": mem_st["peaks"],
                }
                out_meta.write_text(json.dumps(err_rec, indent=2), encoding="utf-8")
                results[tag] = err_rec
                print(f"[R3-A Gen] FAILED {tag}: {err_rec['error']}", flush=True)
                # Abort remaining runs on OOM/error so we inspect cleanly
                break
    finally:
        backend.shutdown()
        shutil.rmtree(scratch_root, ignore_errors=True)
        time.sleep(1.5)
        gc.collect()
    post_all = capture_system_memory_snapshot(include_pdh=True)
    return {
        "pre_snapshot": pre_all,
        "post_shutdown_snapshot": post_all,
        "delta_gpu_post_shutdown_mb": round(post_all["gpu_dedicated_used_mb"] - pre_all["gpu_dedicated_used_mb"], 1),
        "delta_commit_post_shutdown_mb": round(post_all["commit_used_mb"] - pre_all["commit_used_mb"], 1),
        "candidates": results,
    }


def evaluate_all_untextured_metrics(gen_report: dict[str, Any]) -> dict[str, Any]:
    """Compute exact untextured geometry & topology metrics for B0, B1, C, R1-R3."""
    b0_orig_head = DRAKE_PROJ / r"components\comp_d7339e554c7d\raw\drake_orig_head_extracted.glb"
    b1_c2_prep = DRAKE_PROJ / r"components\comp_d7339e554c7d\working\ccand_e9ae64be0001_prepared.glb"
    b1_c2_raw = DRAKE_PROJ / r"components\comp_d7339e554c7d\candidates\20261226_204957_Drake Head_c1_s108_r380_3e336c.glb"
    b1_master = DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d_assembled_master.glb"
    c_proxy_70k = DRAKE_PROJ / r"textures\phase5a1_v01\uv_4k\drake_70k_uv.glb"

    print("[R3-A Metrics] Measuring untextured geometry & topology...", flush=True)
    out: dict[str, Any] = {}
    ref_b1 = evaluate_regional_geometry_untextured(b1_c2_raw, notes="Existing 380^3 independent Drake Head C2 (raw)")
    out["B1_existing_c2_380_raw"] = ref_b1.model_dump(mode="json")
    out["B1_existing_c2_380_prep"] = evaluate_regional_geometry_untextured(b1_c2_prep, source_normal_var_p90=ref_b1.surface_normal_variation_p90).model_dump(mode="json")
    out["B0_orig_fullbody_head"] = evaluate_regional_geometry_untextured(b0_orig_head, source_normal_var_p90=ref_b1.surface_normal_variation_p90).model_dump(mode="json")
    m_rep = evaluate_regional_geometry_untextured(b1_master, notes="Existing assembled master (2.37M)")
    out["B1_existing_assembled_master"] = m_rep.model_dump(mode="json")
    out["C_existing_70k_proxy"] = evaluate_regional_geometry_untextured(c_proxy_70k, source_normal_var_p90=m_rep.surface_normal_variation_p90).model_dump(mode="json")

    for tag, rec in (gen_report.get("candidates") or {}).items():
        if rec.get("ok") and Path(rec["glb_path"]).exists():
            out[tag] = evaluate_regional_geometry_untextured(
                rec["glb_path"],
                source_normal_var_p90=ref_b1.surface_normal_variation_p90,
                notes=f"New {rec['spec']['octree']}^3 regional head (border={rec['spec']['border']}, cfg={rec['spec']['guidance']})",
            ).model_dump(mode="json")
    return out


def build_derived_assembly_and_budget_proxies(selected_head_glb: Path, selected_tag: str) -> dict[str, Any]:
    """Assemble selected regional head onto a disposable derived copy + build region-budget proxies."""
    if DERIVED_ASM_DIR.exists():
        shutil.rmtree(DERIVED_ASM_DIR, ignore_errors=True)
    DERIVED_ASM_DIR.mkdir(parents=True, exist_ok=True)
    PROXY_DIR.mkdir(parents=True, exist_ok=True)

    # Create isolated derived project copy (never touches Drake_C2_Master/assemblies!)
    proj = ProjectManager.create(DERIVED_ASM_DIR, name="Drake_R3A_Derived", asset_category=AssetCategory.CREATURE)
    mgr = ComponentWorkspaceManager(proj)

    orig_asm = json.loads((DRAKE_PROJ / r"assemblies\asm_4c9feac5cf8d.json").read_text(encoding="utf-8"))
    orig_body = DRAKE_PROJ / r"assemblies\drake_body_trimmed.glb"
    body_copy = proj.assemblies_dir / "drake_body_trimmed.glb"
    shutil.copy2(orig_body, body_copy)

    graph = mgr.init_or_load_assembly(name="Drake_R3A_Derived")
    root_node = graph.nodes[graph.root_component_id]
    root_node.active_mesh_rel_path = r"assemblies\drake_body_trimmed.glb"
    root_node.active_sha256 = compute_file_sha256(body_copy)

    # Copy exact neck socket & cut metadata from existing project metadata (not hardcoded in engine!)
    src_head = orig_asm["nodes"]["comp_d7339e554c7d"]
    src_sock = orig_asm["sockets"]["sock_869bfea6ccc9"]
    sock = AttachmentSocket.model_validate({**src_sock, "owner_component_id": root_node.component_id})
    graph.sockets[sock.socket_id] = sock

    head_node = ComponentNode(
        name=f"Drake Head ({selected_tag})",
        role_tag="head",
        parent_component_id=root_node.component_id,
        attached_socket_id=sock.socket_id,
        assembly_mode="seam_merge",
        source_type="generated_regional",
        cut_spec=RegionCutSpec.model_validate(src_head["cut_spec"]),
        region_strategy="organic_anatomy",
        region_provenance="project_metadata",
        geometry_budget=RegionalGeometryBudget(target_triangles=38000, priority_weight=3.2),
        rigging_readiness=AnatomicalRiggingReadiness(
            socket_cavity_required=True,
            articulation_type="jaw",
            blendshape_capable_topology_required=True,
            rig_bone_hint="head",
            planned_subcomponents=["left_eye", "right_eye", "upper_eyelids", "lower_eyelids", "jaw"],
        ),
    )
    dirs = mgr.ensure_component_dirs(head_node.component_id)
    cand_dst = dirs["candidates"] / f"{selected_tag}.glb"
    shutil.copy2(selected_head_glb, cand_dst)
    cand_sha = compute_file_sha256(cand_dst)

    from forge3d.components.schemas import ComponentCandidateRecord
    cand_rec = ComponentCandidateRecord(
        component_id=head_node.component_id,
        label=selected_tag,
        source_type="generated_regional",
        raw_mesh_rel_path=str(cand_dst.relative_to(proj.root_dir)),
        raw_sha256=cand_sha,
    )
    head_node.candidates.append(cand_rec)
    head_node.active_candidate_id = cand_rec.candidate_id
    graph.nodes[head_node.component_id] = head_node
    mgr.save_assembly(graph)

    svc = AssemblyService(mgr)
    installs = detect_blender_installations()
    bridge = BlenderBridge()
    bridge.launch_and_connect(installs[0].executable, BlenderMode.BACKGROUND)
    try:
        # Step A: Prepare new head with EXACT same oblique neck clip plane as Drake C2 (keep +Z upper head side!)
        prep_spec = CandidatePrepSpec(
            clip_plane_origin=[0.0, 0.28, -0.60],
            clip_plane_normal=[0.0, -0.27563735581699916, 0.9612616959383189],
            remove_micro_specks_only=True,
            clean_degenerates=True,
            auto_detect_pedestal_clip=False,
        )
        print(f"[R3-A Assembly] Preparing {selected_tag}...", flush=True)
        prep_res = svc.prepare_candidate(graph, head_node.component_id, cand_rec.candidate_id, prep_spec, bridge)

        # Step B: Fit head cleanly on preserved head_mount socket transform
        orig_fit = Transform3D.model_validate(src_head["fit_transform"])
        print(f"[R3-A Assembly] Previewing fit (scale={orig_fit.scale[0]})...", flush=True)
        fit_prev = svc.preview_fit(
            graph, head_node.component_id, cand_rec.candidate_id,
            fit_spec=FitTransformSpec(uniform_scale=float(orig_fit.scale[0]), align_normal=False),
            explicit_transform=orig_fit,
            include_ghost_original=False,
            bridge=bridge,
        )

        # Step C: Non-destructive Mode 2 collar-band seam merge preview
        print(f"[R3-A Assembly] Running Mode 2 seam merge preview...", flush=True)
        seam_spec = SeamIntegrationSpec(collar_width_frac=0.055, taubin_iterations=3)
        seam_rec = svc.preview_seam_merge(
            graph,
            head_node.component_id,
            cand_rec.candidate_id,
            seam_spec=seam_spec,
            expected_scale_range=(0.15, 0.90),
            protected_aabbs=list(head_node.cut_spec.protected_aabbs),
            bridge=bridge,
        )
        merged_glb = Path(proj.root_dir) / seam_rec.preview_glb_rel_path
        seam_rep_dict = seam_rec.safety_report.model_dump(mode="json") if seam_rec.safety_report else {}
        out_master = R3A_ROOT / f"drake_r3a_derived_master_{selected_tag}.glb"
        shutil.copy2(merged_glb, out_master)

        # Explicit downstream cache invalidation report
        inv_report = invalidate_downstream_caches_on_replacement(graph, head_node.component_id, compute_file_sha256(out_master))
        mgr.save_assembly(graph)

        # Step D: Build region-budget-weighted optimized proxy (70k total w/ strong head protection!)
        print("[R3-A Proxy] Building region-budget-weighted 70k proxy...", flush=True)
        proxy_res = generate_region_budget_proxy(
            bridge,
            out_master,
            PROXY_DIR,
            target_triangles=70000,
            graph=graph,
            proxy_name=f"drake_r3a_budget70k_{selected_tag}",
            vg_factor=0.88,
            render_silhouette_check=False,
        )

        # Also measure exact head-vs-body face share in derived master and budget proxy!
        import trimesh, numpy as np
        def _head_share(glb_p: Path) -> dict[str, Any]:
            m = trimesh.load(str(glb_p), force="mesh", process=False)
            fc = m.vertices[m.faces].mean(axis=1)
            bfc = np.stack([fc[:, 0], -fc[:, 2], fc[:, 1]], axis=1)
            sd = np.dot(bfc - np.array([0.0, -0.46, 0.565]), np.array([0.0, -0.275637, 0.961262]))
            hf = int((sd > 0).sum())
            return {"total_f": int(len(m.faces)), "head_f": hf, "head_pct": round(100.0 * hf / max(1, len(m.faces)), 2)}

        return {
            "selected_tag": selected_tag,
            "selected_head_glb": str(selected_head_glb),
            "prepared_head_glb": str(Path(proj.root_dir) / head_node.prepared_mesh_rel_path),
            "derived_master_glb": str(out_master),
            "derived_master_bytes": int(out_master.stat().st_size),
            "derived_master_head_share": _head_share(out_master),
            "budget_70k_proxy_glb": proxy_res.output_glb_path,
            "budget_70k_proxy_head_share": _head_share(Path(proxy_res.output_glb_path)),
            "budget_70k_metrics": proxy_res.model_dump(mode="json"),
            "safety_report": seam_rep_dict,
            "cache_invalidation": inv_report,
            "prep_removed_specks": prep_res.get("removed_micro_speck_islands", 0),
        }
    finally:
        bridge.disconnect(graceful=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--assemble-tag", default="", help="Override which generated candidate to assemble (default: best ok)")
    ap.add_argument("--no-flashvdm", action="store_true")
    args = ap.parse_args()

    R3A_ROOT.mkdir(parents=True, exist_ok=True)
    gen_json = R3A_ROOT / "r3a_generation_report.json"
    if args.skip_gen and gen_json.exists():
        gen_report = json.loads(gen_json.read_text(encoding="utf-8"))
    else:
        gen_report = run_generation_matrix(try_flashvdm_first=(not args.no_flashvdm))
        gen_json.write_text(json.dumps(gen_report, indent=2), encoding="utf-8")

    metrics = evaluate_all_untextured_metrics(gen_report)
    (R3A_ROOT / "r3a_untextured_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.assemble_tag:
        sel_tag = args.assemble_tag
        sel_glb = Path(gen_report["candidates"][sel_tag]["glb_path"])
        asm_rep = build_derived_assembly_and_budget_proxies(sel_glb, sel_tag)
        (R3A_ROOT / "r3a_derived_assembly_report.json").write_text(json.dumps(asm_rep, indent=2), encoding="utf-8")
        print(f"[R3-A] Derived assembly DONE: {asm_rep['derived_master_glb']} | safety={asm_rep['safety_report']['overall_status']}", flush=True)
    else:
        print("[R3-A] Generation + untextured metrics DONE. Inspect candidates before running --assemble-tag!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
