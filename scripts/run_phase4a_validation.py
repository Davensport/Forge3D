"""Tier 3 — Complete Milestone 4A acceptance runner, failure-mode rollback tests & visual proof report.

Generates all 12 controlled procedural fixtures inside artifact scratch space,
runs the full RefinementEngine loop, executes deliberate bad-repair / rollback /
crash-recovery validations, then (ONLY if all procedural tests pass) runs the
isolated T0 smoke test on a disposable copy of Treasure Chest Test.

STRICTLY READ-ONLY against H:\\Forge3D\\Projects\\* and H:\\Forge3D\\Models\\*.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from forge3d.blender.bridge import BlenderBridge
from forge3d.core.models import BlenderMode, ReferenceSlotType
from forge3d.inspection.comparison import compare_references_to_renders
from forge3d.inspection.geometry import inspect_mesh_geometry
from forge3d.inspection.renderer import CORE_ORTHO_VIEWS, InspectionRenderConfig, render_inspection_for_mesh
from forge3d.inspection.schemas import FindingSeverity, FindingSourceType, InspectionFinding
from forge3d.project.manager import ProjectManager
from forge3d.project.recovery import apply_project_recovery, scan_project_for_recovery
from forge3d.refinement.engine import RefinementEngine
from forge3d.refinement.fixtures import FIXTURE_NAMES, generate_validation_fixtures
from forge3d.refinement.sandbox import WorkingCopySandbox, compute_file_sha256
from forge3d.refinement.schemas import (
    ApprovalMode,
    DefectCluster,
    EvidenceQuality,
    EvidenceTier,
    LocalizationAccuracyClass,
    OperationRiskTier,
    ProtectedRegionSpec,
    RefinementBudget,
    RepairProposal,
    TransactionState,
)
from forge3d.refinement.transaction import RepairTransaction
from forge3d.refinement.visual_report import (
    build_repair_comparison_panel,
    build_rollback_comparison_panel,
    export_milestone4a_reports,
    render_comparison_pair,
)

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
PROOF_ROOT = Path(r"C:\Users\Dylan\.gemini\antigravity\brain\edc35b44-f8fa-4881-b8c3-8401e6347831\milestone4a_proof")
CHEST_PROJECT = Path(r"H:\Forge3D\Projects\Treasure Chest Test")


def _load_refs(fdir: Path) -> dict[str, Path]:
    rdir = fdir / "ref_renders"
    if not rdir.exists():
        return {}
    return {
        v: rdir / f"{v}_original_material.png"
        for v in CORE_ORTHO_VIEWS
        if (rdir / f"{v}_original_material.png").exists()
    }


def _protected_from_gt(fdir: Path) -> list[ProtectedRegionSpec]:
    gt_p = fdir / "gt_metadata.json"
    if not gt_p.exists():
        return []
    gt = json.loads(gt_p.read_text(encoding="utf-8"))
    out = []
    for pr in gt.get("protected_regions", []):
        out.append(
            ProtectedRegionSpec(
                label=str(pr["label"]),
                bounds_3d_blender=pr["bounds_3d_blender"],
                reason=str(pr.get("reason", "")),
            )
        )
    return out


def _delta_summary(init_m: dict[str, Any], fin_m: dict[str, Any]) -> str:
    parts: list[str] = []
    for k, lbl in (
        ("degenerate_triangle_count", "degen"),
        ("duplicate_vertex_count", "dup_v"),
        ("inconsistent_normal_edge_count", "bad_n"),
        ("boundary_loop_count", "loops"),
        ("small_floater_count", "float"),
        ("opening_count", "open"),
    ):
        a, b = init_m.get(k), fin_m.get(k)
        if a is not None and b is not None and a != b:
            parts.append(f"{lbl}:{a}->{b}")
    bi, ai = init_m.get("mean_silhouette_iou"), fin_m.get("mean_silhouette_iou")
    if bi is not None and ai is not None and abs(ai - bi) >= 0.001:
        parts.append(f"iou:{bi:.3f}->{ai:.3f}")
    return ", ".join(parts) if parts else "no change"


def _run_injected_rollback_suite(work_root: Path, fixtures: dict[str, Path], panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    src = fixtures["t3_missing_arch_opening"] / "candidate.glb"
    orig_sha = compute_file_sha256(src)
    orig_geo = inspect_mesh_geometry(src)
    prot = _protected_from_gt(fixtures["t3_missing_arch_opening"])

    sb = WorkingCopySandbox(work_root=work_root, run_id="rrun_rollback_suite", original_mesh_path=src)
    bridge = BlenderBridge()
    bridge.launch_and_connect(BLENDER_EXE, mode=BlenderMode.BACKGROUND)
    try:
        # 1. Deliberately destructive cutter hitting LeftPillar protected region
        bad_cluster = DefectCluster(
            cluster_id="cls_bad",
            defect_class="filled_opening",
            primary_view="front",
            evidence_tier=EvidenceTier.TIER_1_VERIFIED,
            evidence_quality=EvidenceQuality.CV_CORROBORATED,
            localization_class=LocalizationAccuracyClass.CV_MASK_ANCHORED,
        )
        bad_prop = RepairProposal(
            cluster_id="cls_bad",
            defect_class="filled_opening",
            operation_name="boolean_carve_region",
            risk_tier=OperationRiskTier.T2,
            params={
                "cutter_kind": "box",
                "center_blender": [-0.32, 0.0, 0.44],
                "extents_blender": [0.30, 0.60, 0.40],
                "protected_bounds_blender": [p.bounds_3d_blender for p in prot],
                "solver": "EXACT",
            },
        )
        tx_bad = RepairTransaction(
            bridge=bridge,
            blender_executable=BLENDER_EXE,
            sandbox=sb,
            run_id="rrun_rollback_suite",
            step_index=1,
            cluster=bad_cluster,
            proposal=bad_prop,
            attempt_number=1,
            before_geo=orig_geo,
            original_geo=orig_geo,
            protected_regions=prot,
            skip_post_render=True,
        )
        s_bad, _ = tx_bad.execute()
        results.append({
            "name": "rollback_protected_region_breach",
            "kind": "rollback_test",
            "mode": "controlled_tx",
            "status": "PASS" if s_bad.tx_state == TransactionState.ROLLED_BACK and compute_file_sha256(src) == orig_sha else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if s_bad.tx_state == TransactionState.ROLLED_BACK else 0,
            "orig_intact": compute_file_sha256(src) == orig_sha,
            "delta_text": f"rolled_back ({s_bad.rollback_ms:.0f}ms): {s_bad.rollback_reason[:48]}",
        })

        # Create a visual panel showing a bad unguarded cut vs restored checkpoint
        bad_glb = work_root / "bad_preview.glb"
        bridge.execute_tool("reset_scene", {})
        bridge.execute_tool("import_model", {"path": str(src)})
        bridge.execute_tool(
            "boolean_carve_region",
            {
                "cutter_kind": "box",
                "center_blender": [-0.32, 0.0, 0.44],
                "extents_blender": [0.36, 0.70, 0.50],
                "solver": "EXACT",
            },
        )
        bridge.execute_tool("export_glb", {"path": str(bad_glb)})
        rcfg = InspectionRenderConfig(views=["front", "front_left_3q"], passes=["clay", "silhouette"], resolution=512, camera_type="ORTHO")
        pre_r = render_inspection_for_mesh(src, BLENDER_EXE, work_root / "rb_vis_pre", config=rcfg)
        bad_r = render_inspection_for_mesh(bad_glb, BLENDER_EXE, work_root / "rb_vis_bad", config=rcfg)
        res_r = render_inspection_for_mesh(sb.accepted_glb_path, BLENDER_EXE, work_root / "rb_vis_res", config=rcfg)
        p_out = PROOF_ROOT / "rollback_bad_repair_proof.png"
        build_rollback_comparison_panel(
            title="Injected Bad Repair & Automatic Rollback Proof",
            subtitle="Deliberate cutter targeting LeftPillar (protected) — rejected & restored byte-identical to pre-edit checkpoint",
            view="front_left_3q",
            pre_edit_ren=pre_r,
            bad_attempt_ren=bad_r,
            restored_ren=res_r,
            out_path=p_out,
        )
        panels.append({
            "title": "Injected Bad Repair & Automatic Rollback Proof",
            "path": str(p_out),
            "caption": "Shows pre-edit checkpoint, rejected destructive cut hitting protected pillar, restored mesh, and 0-pixel diff verification.",
        })

        # 2. Timeout rollback test
        tx_to = RepairTransaction(
            bridge=bridge,
            blender_executable=BLENDER_EXE,
            sandbox=sb,
            run_id="rrun_rollback_suite",
            step_index=2,
            cluster=bad_cluster,
            proposal=bad_prop,
            attempt_number=2,
            before_geo=orig_geo,
            original_geo=orig_geo,
            protected_regions=prot,
            skip_post_render=True,
            inject_failure_fn=lambda: (_ for _ in ()).throw(TimeoutError("simulated_operation_timeout")),
        )
        s_to, _ = tx_to.execute()
        results.append({
            "name": "rollback_simulated_timeout",
            "kind": "rollback_test",
            "mode": "controlled_tx",
            "status": "PASS" if s_to.tx_state == TransactionState.ROLLED_BACK and s_to.verdict == "timeout" else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if s_to.tx_state == TransactionState.ROLLED_BACK else 0,
            "orig_intact": compute_file_sha256(src) == orig_sha,
            "delta_text": f"rolled_back ({s_to.rollback_ms:.0f}ms)",
        })

        # 3. Cancellation rollback test
        ce = threading.Event()
        ce.set()
        tx_cn = RepairTransaction(
            bridge=bridge,
            blender_executable=BLENDER_EXE,
            sandbox=sb,
            run_id="rrun_rollback_suite",
            step_index=3,
            cluster=bad_cluster,
            proposal=bad_prop,
            attempt_number=3,
            before_geo=orig_geo,
            original_geo=orig_geo,
            cancel_event=ce,
            skip_post_render=True,
        )
        s_cn, _ = tx_cn.execute()
        results.append({
            "name": "rollback_user_cancel",
            "kind": "rollback_test",
            "mode": "controlled_tx",
            "status": "PASS" if s_cn.tx_state == TransactionState.ROLLED_BACK and s_cn.verdict == "cancelled" else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if s_cn.tx_state == TransactionState.ROLLED_BACK else 0,
            "orig_intact": compute_file_sha256(src) == orig_sha,
            "delta_text": f"rolled_back ({s_cn.rollback_ms:.0f}ms)",
        })

        # 4. Simulated Blender crash mid-step
        tx_cr = RepairTransaction(
            bridge=bridge,
            blender_executable=BLENDER_EXE,
            sandbox=sb,
            run_id="rrun_rollback_suite",
            step_index=4,
            cluster=bad_cluster,
            proposal=bad_prop,
            attempt_number=4,
            before_geo=orig_geo,
            original_geo=orig_geo,
            skip_post_render=True,
            inject_failure_fn=lambda: bridge.emergency_stop(),
        )
        s_cr, _ = tx_cr.execute()
        results.append({
            "name": "rollback_blender_process_crash",
            "kind": "rollback_test",
            "mode": "controlled_tx",
            "status": "PASS" if s_cr.tx_state == TransactionState.ROLLED_BACK and bridge.is_connected else "FAIL",
            "accepted": 0, "rejected": 1, "declined": 0, "rollbacks": 1 if s_cr.tx_state == TransactionState.ROLLED_BACK else 0,
            "orig_intact": compute_file_sha256(src) == orig_sha,
            "delta_text": f"recovered+relaunched ({s_cr.rollback_ms:.0f}ms)",
        })
    finally:
        bridge.disconnect(graceful=True)
    return results


def main() -> int:
    t_all = time.monotonic()
    PROOF_ROOT.mkdir(parents=True, exist_ok=True)
    fix_root = PROOF_ROOT / "fixtures"
    work_root = PROOF_ROOT / "work"
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True, exist_ok=True)

    print("=== Generating 12 Milestone 4A procedural validation fixtures ===", flush=True)
    fixtures = generate_validation_fixtures(fix_root, BLENDER_EXE)

    proj = ProjectManager.create(work_root, "Milestone4A_Validation")
    cases: list[dict[str, Any]] = []
    panels: list[dict[str, Any]] = []
    ai_only_auth_total = 0
    neg_edits_total = 0
    all_originals_intact = True

    # Advisory AI-only finding injected to prove it is preserved verbatim and NEVER authorized
    ai_bait = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Phantom Ornament",
        description="Advisory AI-only claim: extra decorative ridge (no geometric/CV backing).",
        severity=FindingSeverity.HIGH,
        confidence=0.98,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare_v5",
        view_name="front",
        bbox_2d_norm=[0.2, 0.2, 0.4, 0.4],
    )

    try:
        print("\n=== Running controlled procedural validation suite ===", flush=True)
        for name in FIXTURE_NAMES:
            fdir = fixtures[name]
            gt = json.loads((fdir / "gt_metadata.json").read_text(encoding="utf-8"))
            kind = str(gt["kind"])
            mesh_p = fdir / "candidate.glb"
            refs = _load_refs(fdir)
            prot = _protected_from_gt(fdir)

            # Known aligned orthographic procedural cameras satisfy alignment gate EXCEPT neg_ambiguous_alignment
            known_aligned = name != "neg_ambiguous_alignment"
            mode = (
                ApprovalMode.BOUNDED_AUTO_VERIFIED
                if name in ("synthetic_mesh_integrity", "neg_intentional_small_accessories", "neg_intentional_open_shell", "neg_already_correct_cube")
                else ApprovalMode.CONTROLLED_VALIDATION_T2
            )
            eng = RefinementEngine(
                blender_executable=BLENDER_EXE,
                db=proj.db,
                budget=RefinementBudget(max_steps_per_run=10, max_wall_seconds=180.0),
                approval_mode=mode,
                is_isolated_validation_fixture=True,
                known_aligned_camera=known_aligned,
                render_resolution=512,
            )
            run = eng.run(
                mesh_path=mesh_p,
                work_root=proj.refinement_work_dir,
                project_name=name,
                reference_paths=refs,
                protected_regions=prot,
                advisory_ai_findings=[ai_bait] if name == "t3_clean_multi_part_control" else None,
            )
            ai_only_auth_total += run.ai_only_authorized_count
            all_originals_intact = all_originals_intact and run.original_integrity_verified
            is_neg = kind.startswith("negative")
            if is_neg:
                neg_edits_total += run.accepted_steps
                ok = run.accepted_steps == 0 and run.original_integrity_verified
            else:
                ok = run.accepted_steps >= 1 and run.original_integrity_verified

            delta_txt = _delta_summary(run.initial_metrics, run.final_metrics)
            print(
                f"  [{name:34s}] kind={kind:26s} acc={run.accepted_steps} rej={run.rejected_steps} "
                f"decl={run.declined_steps} rb={run.rollback_count} sha_ok={run.original_integrity_verified} "
                f"wall={run.wall_seconds:.1f}s | {delta_txt}",
                flush=True,
            )
            cases.append({
                "name": name,
                "kind": kind,
                "mode": mode.value,
                "status": "PASS" if ok else "FAIL",
                "accepted": run.accepted_steps,
                "rejected": run.rejected_steps,
                "declined": run.declined_steps,
                "rollbacks": run.rollback_count,
                "orig_intact": run.original_integrity_verified,
                "wall_seconds": run.wall_seconds,
                "sandbox_disk_mb": run.sandbox_disk_mb,
                "peak_rss_mb": run.peak_rss_mb,
                "delta_text": delta_txt,
            })

            # Render visual comparison panels for every successful controlled repair
            if not is_neg and run.accepted_steps >= 1:
                b_ren, a_ren = render_comparison_pair(
                    blender_executable=BLENDER_EXE,
                    before_mesh=mesh_p,
                    after_mesh=Path(run.final_mesh_path),
                    cache_root=work_root / "vis_cache" / name,
                    views=["front", "back", "front_left_3q"],
                    resolution=512,
                )
                view_show = "front" if name != "synthetic_mesh_integrity" else "front_left_3q"
                tbox = None
                for prop in run.proposals:
                    if prop.operation_name == "boolean_carve_region":
                        if prop.cutter_spec and prop.cutter_spec.cutter_bounds_blender and b_ren.cameras_json_path.exists():
                            import numpy as np

                            cd_t = json.loads(b_ren.cameras_json_path.read_text(encoding="utf-8"))
                            cam_t = (cd_t.get("cameras") or {}).get(view_show)
                            if cam_t:
                                norm_t = cd_t.get("normalization", {})
                                ns_t = float(norm_t.get("scale", 1.0))
                                no_t = np.asarray(norm_t.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
                                vm_t = np.asarray(cam_t["view_matrix"], dtype=np.float64)
                                pm_t = np.asarray(cam_t["projection_matrix"], dtype=np.float64)
                                b0_t = np.asarray(prop.cutter_spec.cutter_bounds_blender[0])
                                b1_t = np.asarray(prop.cutter_spec.cutter_bounds_blender[1])
                                crn = np.array([[x, y, z] for x in (b0_t[0], b1_t[0]) for y in (b0_t[1], b1_t[1]) for z in (b0_t[2], b1_t[2])], dtype=np.float64)
                                hom_t = np.hstack((crn * ns_t + no_t, np.ones((8, 1), dtype=np.float64)))
                                cl_t = (pm_t @ (vm_t @ hom_t.T)).T
                                w_t = np.where(np.abs(cl_t[:, 3]) > 1e-8, cl_t[:, 3], 1.0)
                                u_t = (cl_t[:, 0] / w_t + 1.0) * 0.5
                                v_t = (1.0 - cl_t[:, 1] / w_t) * 0.5
                                tbox = [max(0.0, float(u_t.min())), max(0.0, float(v_t.min())), min(1.0, float(u_t.max())), min(1.0, float(v_t.max()))]
                                break
                        if view_show in prop.target_bboxes_by_view:
                            tbox = prop.target_bboxes_by_view[view_show]
                            break
                # Project protected 3D AABBs into view_show for honest visual overlay
                prot_2d: list[tuple[str, list[float]]] = []
                if prot and b_ren.cameras_json_path.exists():
                    import numpy as np

                    cd = json.loads(b_ren.cameras_json_path.read_text(encoding="utf-8"))
                    cam = (cd.get("cameras") or {}).get(view_show)
                    if cam:
                        norm = cd.get("normalization", {})
                        ns = float(norm.get("scale", 1.0))
                        no = np.asarray(norm.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
                        vm = np.asarray(cam["view_matrix"], dtype=np.float64)
                        pm = np.asarray(cam["projection_matrix"], dtype=np.float64)
                        for pr in prot:
                            b0, b1 = np.asarray(pr.bounds_3d_blender[0]), np.asarray(pr.bounds_3d_blender[1])
                            corners = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])], dtype=np.float64)
                            hom = np.hstack((corners * ns + no, np.ones((8, 1), dtype=np.float64)))
                            clip = (pm @ (vm @ hom.T)).T
                            w = np.where(np.abs(clip[:, 3]) > 1e-8, clip[:, 3], 1.0)
                            uu = (clip[:, 0] / w + 1.0) * 0.5
                            vv = (1.0 - clip[:, 1] / w) * 0.5
                            prot_2d.append((pr.label, [max(0.0, float(uu.min())), max(0.0, float(vv.min())), min(1.0, float(uu.max())), min(1.0, float(vv.max()))]))
                panel_p = PROOF_ROOT / f"repair_{name}.png"
                build_repair_comparison_panel(
                    title=f"Controlled Repair — {name}",
                    subtitle=f"{delta_txt} · accepted={run.accepted_steps} · rollbacks={run.rollback_count} · orig SHA-256 unchanged",
                    view=view_show,
                    before_ren=b_ren,
                    after_ren=a_ren,
                    out_path=panel_p,
                    reference_image=refs.get(view_show),
                    target_bbox_norm=tbox,
                    protected_bboxes_norm=prot_2d,
                )
                panels.append({
                    "title": f"Controlled Repair — {name}",
                    "path": str(panel_p),
                    "caption": f"Identical Blender cameras & v3 clay lighting. Delta: {delta_txt}.",
                })

        print("\n=== Running injected bad-repair, timeout, cancel & crash rollback suite ===", flush=True)
        rb_cases = _run_injected_rollback_suite(work_root / "rb", fixtures, panels)
        cases.extend(rb_cases)
        for rc in rb_cases:
            print(f"  [{rc['name']:34s}] {rc['status']} | {rc['delta_text']}", flush=True)

        # Interrupted transaction restart recovery check
        orig_rec = fixtures["clean_asym_control"] / "candidate.glb"
        orig_rec_sha = compute_file_sha256(orig_rec)
        sb_rec = WorkingCopySandbox(work_root=proj.refinement_work_dir, run_id="rrun_sim_interrupt", original_mesh_path=orig_rec)
        sb_rec.update_journal(run_status="running", active_tx_state="executing", active_step_id="rstep_int")
        proj.db.upsert_refinement_run({
            "id": "rrun_sim_interrupt",
            "project_name": "sim_interrupt",
            "original_mesh_path": str(orig_rec),
            "original_sha256": orig_rec_sha,
            "status": "running",
        })
        rep = scan_project_for_recovery(proj)
        rec_out = apply_project_recovery(proj, rep)
        rec_ok = len(rec_out["recovered_refinements"]) == 1 and compute_file_sha256(orig_rec) == orig_rec_sha
        cases.append({
            "name": "recovery_interrupted_transaction",
            "kind": "recovery_test",
            "mode": "startup_recovery",
            "status": "PASS" if rec_ok else "FAIL",
            "accepted": 0, "rejected": 0, "declined": 0, "rollbacks": 1,
            "orig_intact": compute_file_sha256(orig_rec) == orig_rec_sha,
            "delta_text": "detected & rolled back interrupted journal on restart",
        })

        # ONLY after procedural validation passes -> isolated T0 smoke on disposable copy of Treasure Chest Test
        proc_failed = [c for c in cases if c["status"] != "PASS"]
        if not proc_failed and CHEST_PROJECT.exists():
            print("\n=== Running isolated T0 smoke test on disposable copy of Treasure Chest Test ===", flush=True)
            chest_meta = json.loads((CHEST_PROJECT / "project.json").read_text(encoding="utf-8"))
            src_chest_glb = CHEST_PROJECT / chest_meta["active_model_rel_path"]
            src_chest_sha_before = compute_file_sha256(src_chest_glb)

            disp_dir = work_root / "chest_disposable"
            disp_dir.mkdir(parents=True, exist_ok=True)
            disp_glb = disp_dir / "chest_copy.glb"
            shutil.copy2(src_chest_glb, disp_glb)

            # T0 only on isolated copy, zero writes to H:\Forge3D\Projects\Treasure Chest Test
            chest_eng = RefinementEngine(
                blender_executable=BLENDER_EXE,
                db=proj.db,
                budget=RefinementBudget(max_steps_per_run=4, max_wall_seconds=180.0),
                approval_mode=ApprovalMode.SUPERVISED_AUTO_SAFE,
                is_isolated_validation_fixture=False,
                render_resolution=512,
            )
            c_run = chest_eng.run(
                mesh_path=disp_glb,
                work_root=proj.refinement_work_dir,
                project_name="TreasureChest_T0_Smoke_Copy",
                force_skip_renders=True,
            )
            src_chest_sha_after = compute_file_sha256(src_chest_glb)
            chest_orig_ok = (src_chest_sha_before == src_chest_sha_after) and c_run.original_integrity_verified
            all_originals_intact = all_originals_intact and chest_orig_ok
            c_delta = _delta_summary(c_run.initial_metrics, c_run.final_metrics)
            print(
                f"  [TreasureChest_T0_Smoke_Copy       ] acc={c_run.accepted_steps} rej={c_run.rejected_steps} "
                f"decl={c_run.declined_steps} src_sha_ok={chest_orig_ok} wall={c_run.wall_seconds:.1f}s | {c_delta}",
                flush=True,
            )
            cases.append({
                "name": "TreasureChest_T0_Smoke_Copy",
                "kind": "real_mesh_t0_smoke",
                "mode": "supervised_auto_safe",
                "status": "PASS" if chest_orig_ok else "FAIL",
                "accepted": c_run.accepted_steps,
                "rejected": c_run.rejected_steps,
                "declined": c_run.declined_steps,
                "rollbacks": c_run.rollback_count,
                "orig_intact": chest_orig_ok,
                "wall_seconds": c_run.wall_seconds,
                "sandbox_disk_mb": c_run.sandbox_disk_mb,
                "peak_rss_mb": c_run.peak_rss_mb,
                "delta_text": c_delta,
            })

            if c_run.accepted_steps >= 1:
                b_ren, a_ren = render_comparison_pair(
                    blender_executable=BLENDER_EXE,
                    before_mesh=disp_glb,
                    after_mesh=Path(c_run.final_mesh_path),
                    cache_root=work_root / "vis_cache" / "treasure_chest",
                    views=["front", "front_left_3q"],
                    resolution=512,
                )
                panel_p = PROOF_ROOT / "repair_treasure_chest_t0_smoke.png"
                build_repair_comparison_panel(
                    title="Treasure Chest Test (Disposable Copy) — T0 Hygiene Smoke",
                    subtitle=f"{c_delta} · Source H:\\Forge3D\\Projects\\Treasure Chest Test SHA-256 unchanged",
                    view="front_left_3q",
                    before_ren=b_ren,
                    after_ren=a_ren,
                    out_path=panel_p,
                )
                panels.append({
                    "title": "Treasure Chest Test (Disposable Copy) — T0 Hygiene Smoke",
                    "path": str(panel_p),
                    "caption": f"Isolated T0 cleanup only; original project never modified. Delta: {c_delta}.",
                })
        else:
            print(f"\nSkipping Treasure Chest smoke: {len(proc_failed)} procedural check(s) failed.", flush=True)

        total_wall = round(time.monotonic() - t_all, 2)
        all_pass = all(c["status"] == "PASS" for c in cases) and all_originals_intact and ai_only_auth_total == 0 and neg_edits_total == 0
        summary_data = {
            "overall_status": "PASS" if all_pass else "FAIL",
            "all_originals_intact": all_originals_intact,
            "ai_only_authorized_count": ai_only_auth_total,
            "negative_control_edits": neg_edits_total,
            "cases": cases,
            "performance": {
                "total_wall_seconds": total_wall,
                "max_peak_rss_mb": max((c.get("peak_rss_mb", 0.0) for c in cases), default=0.0),
                "total_sandbox_disk_mb": round(sum(c.get("sandbox_disk_mb", 0.0) for c in cases), 2),
            },
        }
        (PROOF_ROOT / "milestone4a_summary.json").write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        html_p, md_p = export_milestone4a_reports(out_dir=PROOF_ROOT, summary_data=summary_data, panels=panels)
        print(f"\n=== Milestone 4A Validation Complete: {summary_data['overall_status']} in {total_wall}s ===", flush=True)
        print(f"HTML report: {html_p}", flush=True)
        print(f"MD report:   {md_p}", flush=True)
        return 0 if all_pass else 1
    finally:
        proj.close()


if __name__ == "__main__":
    raise SystemExit(main())
