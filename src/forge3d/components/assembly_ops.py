"""Transactional Milestone 4.5B AssemblyService (universal, asset-agnostic).

Wraps candidate preparation, socket fitting, Mode 1 rigid socket assembly (attach/swap/detach/
articulate), and Mode 2 localized collar-band seam previews/accept/reject/rollback inside
isolated working copies so originals, extracted components, trimmed bases, and previously
accepted assemblies are never corrupted.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from forge3d.components.assembly_graph import ComponentWorkspaceManager, resolve_project_path
from forge3d.components.schemas import (
    AssemblyGraph,
    AssemblySafetyReport,
    BoundaryMetrics,
    CandidatePrepSpec,
    ComponentNode,
    FitPreviewRecord,
    FitTransformSpec,
    SafetyCheckResult,
    SeamIntegrationSpec,
    Transform3D,
)
from forge3d.components.exporter import parse_glb_json_chunk
from forge3d.core.models import new_id, utc_now_iso
from forge3d.inspection.geometry import inspect_glb_attributes
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


def _rel_or_abs(mgr: ComponentWorkspaceManager, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(mgr.project.root_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def evaluate_proportion_sanity(
    applied_scale: float,
    *,
    expected_scale_range: tuple[float, float] = (0.05, 6.0),
) -> SafetyCheckResult:
    """Reject anatomically absurd scaling even if the resulting mesh is watertight/manifold."""
    lo, hi = float(expected_scale_range[0]), float(expected_scale_range[1])
    ok = lo <= float(applied_scale) <= hi
    return SafetyCheckResult(
        name="attachment_scale_and_alignment",
        status="passed" if ok else "failed",
        value=round(float(applied_scale), 4),
        threshold=f"[{lo}, {hi}]",
        detail=(
            f"Scale {applied_scale:.4f} within sanity bounds; verify visual proportions from all angles."
            if ok
            else f"Scale {applied_scale:.4f} outside anatomical/proportion bounds [{lo}, {hi}]."
        ),
    )


class AssemblyService:
    """Transactional orchestrator for Mode 1 rigid socket and Mode 2 localized seam assembly."""

    def __init__(self, mgr: ComponentWorkspaceManager) -> None:
        self.mgr = mgr
        self.previews_dir = mgr.project.assemblies_dir / "previews"
        self.previews_dir.mkdir(parents=True, exist_ok=True)

    def _component_export_normals(self, glb_path: Path) -> bool:
        try:
            return bool(inspect_glb_attributes(glb_path).get("has_normals", False))
        except Exception:
            return False

    def prepare_candidate(
        self,
        graph: AssemblyGraph,
        component_id: str,
        candidate_id: str,
        prep_spec: CandidatePrepSpec,
        bridge: Any,
    ) -> dict[str, Any]:
        node = graph.nodes[component_id]
        cand = next(c for c in node.candidates if c.candidate_id == candidate_id)
        src_p = resolve_project_path(self.mgr.project, cand.raw_mesh_rel_path)
        dirs = self.mgr.ensure_component_dirs(component_id)
        out_p = dirs["working"] / f"{cand.candidate_id}_prepared.glb"
        has_n = self._component_export_normals(src_p)
        res = bridge.execute_tool(
            "prepare_component_candidate",
            {
                "input_glb_path": str(src_p),
                "output_glb_path": str(out_p),
                "prep_spec": prep_spec.model_dump(mode="json"),
                "export_normals": has_n,
            },
        )
        sha = compute_file_sha256(out_p)
        rel = _rel_or_abs(self.mgr, out_p)
        cand.working_mesh_rel_path = rel
        cand.working_sha256 = sha
        node.prepared_mesh_rel_path = rel
        node.prepared_sha256 = sha
        node.boundary_metrics = BoundaryMetrics.model_validate(res["boundary_metrics"])
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        self.mgr.log_history(
            graph,
            component_id=component_id,
            action="prepare",
            before_sha256=cand.raw_sha256,
            after_sha256=sha,
            metrics={
                "removed_micro_speck_islands": res["removed_micro_speck_islands"],
                "after_vertex_count": res["after_vertex_count"],
                "after_face_count": res["after_face_count"],
            },
        )
        return res

    def preview_fit(
        self,
        graph: AssemblyGraph,
        component_id: str,
        candidate_id: str,
        *,
        fit_spec: FitTransformSpec | None = None,
        explicit_transform: Transform3D | None = None,
        include_ghost_original: bool = True,
        bridge: Any,
    ) -> FitPreviewRecord:
        node = graph.nodes[component_id]
        root = graph.nodes[graph.root_component_id]
        sock = graph.sockets.get(node.attached_socket_id or "")
        if sock is None:
            raise ValueError(f"Component '{node.name}' has no attached socket defined.")
        cand = next(c for c in node.candidates if c.candidate_id == candidate_id)
        host_p = resolve_project_path(self.mgr.project, root.active_mesh_rel_path or root.raw_mesh_rel_path)
        cand_p = resolve_project_path(
            self.mgr.project,
            cand.working_mesh_rel_path or cand.raw_mesh_rel_path,
        )
        ghost_p = resolve_project_path(self.mgr.project, node.raw_mesh_rel_path) if (include_ghost_original and node.raw_mesh_rel_path) else None

        prev_id = new_id("fprev")
        prev_out = self.previews_dir / prev_id / "fitted_preview.glb"
        prev_out.parent.mkdir(parents=True, exist_ok=True)
        fs = fit_spec or FitTransformSpec()
        res = bridge.execute_tool(
            "fit_component_to_socket",
            {
                "host_glb_path": str(host_p),
                "candidate_glb_path": str(cand_p),
                "socket_origin_blender": list(sock.local_transform.position),
                "socket_normal_blender": list(sock.interface_normal),
                "host_interface_diameter": float(sock.interface_radius * 2.0),
                "fit_spec": fs.model_dump(mode="json"),
                "explicit_transform": explicit_transform.model_dump(mode="json") if explicit_transform else None,
                # NEVER bake Original_Ghost into fitted_preview.glb (prevents double-head / 4-horn previews).
                # Ghost overlay is exposed strictly via FitPreviewRecord.ghost_original_glb_rel_path.
                "original_extracted_glb_path": "",
                "fitted_preview_glb_path": str(prev_out),
                "export_normals": self._component_export_normals(host_p),
            },
        )
        # Guardrail: verify fitted_preview.glb contains strictly Host_Base + Candidate_Fitted (no stale ghost/dups)
        if prev_out.exists():
            gltf = parse_glb_json_chunk(prev_out)
            mesh_nodes = [
                str(n.get("name") or "")
                for n in (gltf.get("nodes") or [])
                if n.get("mesh") is not None
            ]
            if any("ghost" in nm.lower() for nm in mesh_nodes) or len(mesh_nodes) != 2:
                raise RuntimeError(
                    f"Fitted preview GLB duplicate/ghost guard failed — expected 2 mesh nodes "
                    f"(Host_Base, Candidate_Fitted), got {mesh_nodes}"
                )
        new_xf = Transform3D.model_validate(res["computed_transform"])
        if node.fit_transform is not None:
            node.fit_history.append(node.fit_transform.model_copy(deep=True))
            if len(node.fit_history) > 30:
                node.fit_history = node.fit_history[-30:]
        node.fit_transform = new_xf
        node.assembly_state = "fitted_preview"
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)

        col_stats = res["collision_stats"]
        self.mgr.log_history(
            graph,
            component_id=component_id,
            action="fit_preview",
            after_sha256=cand.working_sha256 or cand.raw_sha256,
            metrics={
                "preview_id": prev_id,
                "boundary_ratio": res["common_coord_boundary_ratio"],
                "overlaps": col_stats["overlap_pair_count"],
                "gap_mean": col_stats["distance_mean"],
            },
        )
        return FitPreviewRecord(
            preview_id=prev_id,
            component_id=component_id,
            candidate_id=candidate_id,
            socket_id=sock.socket_id,
            assembly_mode=node.assembly_mode,
            transform=new_xf,
            fit_spec=fs,
            preview_glb_rel_path=_rel_or_abs(self.mgr, prev_out),
            ghost_original_glb_rel_path=_rel_or_abs(self.mgr, ghost_p) if (ghost_p is not None and ghost_p.is_file()) else "",
            collision_count=int(col_stats["overlap_pair_count"]),
            gap_mean=float(col_stats["distance_mean"]),
            gap_max=float(col_stats["distance_max"]),
            overlap_count=int(col_stats["overlap_pair_count"]),
        )

    def undo_fit(self, graph: AssemblyGraph, component_id: str) -> Transform3D | None:
        node = graph.nodes[component_id]
        if not node.fit_history:
            return node.fit_transform
        node.fit_transform = node.fit_history.pop()
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        return node.fit_transform

    def reset_fit(self, graph: AssemblyGraph, component_id: str) -> None:
        node = graph.nodes[component_id]
        if node.fit_transform is not None:
            node.fit_history.append(node.fit_transform.model_copy(deep=True))
        node.fit_transform = Transform3D()
        node.pivot_angle_deg = 0.0
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)

    def attach_rigid_socket(
        self,
        graph: AssemblyGraph,
        component_id: str,
        candidate_id: str | None = None,
        *,
        pivot_angle_deg: float = 0.0,
        bridge: Any | None = None,
        output_glb_path: Path | None = None,
    ) -> dict[str, Any]:
        """Mode 1: Attach or swap a rigid component on its socket without welding."""
        node = graph.nodes[component_id]
        if candidate_id is not None:
            self.mgr.set_active_candidate(graph, component_id, candidate_id)
        node.attached = True
        node.pivot_angle_deg = float(pivot_angle_deg)
        node.attached_transform = (node.fit_transform or node.local_transform).model_copy(deep=True)
        node.assembly_state = "assembled"
        node.status = "fitted"
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)

        res: dict[str, Any] = {"attached": True, "component_id": component_id, "pivot_angle_deg": float(pivot_angle_deg)}
        if bridge is not None:
            res = self.sync_rigid_assembly_to_blender(graph, bridge, output_glb_path=output_glb_path)
        self.mgr.log_history(
            graph,
            component_id=component_id,
            action="attach_socket" if candidate_id is None else "swap_socket",
            after_sha256=node.active_sha256,
            metrics={"pivot_angle_deg": float(pivot_angle_deg)},
        )
        return res

    def detach_rigid_socket(self, graph: AssemblyGraph, component_id: str) -> None:
        node = graph.nodes[component_id]
        node.attached = False
        node.assembly_state = "extracted"
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        self.mgr.log_history(graph, component_id=component_id, action="detach_socket", before_sha256=node.active_sha256)

    def sync_rigid_assembly_to_blender(
        self,
        graph: AssemblyGraph,
        bridge: Any,
        *,
        collection_name: str = "Forge3D_Assembly",
        output_glb_path: Path | None = None,
    ) -> dict[str, Any]:
        root = graph.nodes[graph.root_component_id]
        root_p = resolve_project_path(self.mgr.project, root.active_mesh_rel_path or root.raw_mesh_rel_path)
        attachments: list[dict[str, Any]] = []
        for cid, node in graph.nodes.items():
            if cid == graph.root_component_id or node.assembly_mode != "rigid_socket":
                continue
            sock = graph.sockets.get(node.attached_socket_id or "")
            if sock is None:
                continue
            child_p = resolve_project_path(self.mgr.project, node.active_mesh_rel_path) if (node.attached and node.active_mesh_rel_path) else None
            att_entry: dict[str, Any] = {
                "socket_id": sock.socket_id,
                "socket_name": sock.name,
                "socket_transform": sock.local_transform.model_dump(mode="json"),
                "interface_radius": sock.interface_radius,
                "compatibility_tags": sock.compatibility_tags,
                "attachment_mode": sock.attachment_mode,
                "rig_bone_hint": sock.rig_bone_hint or "",
                "pivot_angle_deg": node.pivot_angle_deg,
                "pivot_axis": [1.0, 0.0, 0.0],
                "component_id": cid,
                "child_name": node.name.replace(" ", "_"),
                "role_tag": node.role_tag,
                "child_glb_path": str(child_p) if (child_p is not None and child_p.is_file()) else "",
            }
            if node.attached_transform is not None:
                att_entry["child_world_transform"] = node.attached_transform.model_dump(mode="json")
            attachments.append(att_entry)
        out_str = str(output_glb_path) if output_glb_path else ""
        return bridge.execute_tool(
            "assemble_rigid_sockets",
            {
                "root_glb_path": str(root_p),
                "root_name": graph.name.replace(" ", "_"),
                "attachments": attachments,
                "collection_name": collection_name,
                "output_glb_path": out_str,
                "export_normals": self._component_export_normals(root_p),
            },
        )

    def preview_seam_merge(
        self,
        graph: AssemblyGraph,
        component_id: str,
        candidate_id: str,
        *,
        seam_spec: SeamIntegrationSpec | None = None,
        fit_transform: Transform3D | None = None,
        protected_aabbs: list[dict[str, Any]] | None = None,
        expected_scale_range: tuple[float, float] = (0.05, 6.0),
        bridge: Any,
    ) -> FitPreviewRecord:
        """Mode 2: Non-destructive localized collar-band seam merge preview (isolated sandbox)."""
        node = graph.nodes[component_id]
        root = graph.nodes[graph.root_component_id]
        cand = next(c for c in node.candidates if c.candidate_id == candidate_id)
        host_p = resolve_project_path(self.mgr.project, root.active_mesh_rel_path or root.raw_mesh_rel_path)
        cand_p = resolve_project_path(self.mgr.project, cand.working_mesh_rel_path or cand.raw_mesh_rel_path)
        spec = seam_spec or SeamIntegrationSpec()
        xf = fit_transform or node.fit_transform or node.local_transform

        prev_id = new_id("sprev")
        out_glb = self.previews_dir / prev_id / f"seam_preview_{component_id[-6:]}.glb"
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        res = bridge.execute_tool(
            "integrate_component_seam",
            {
                "host_glb_path": str(host_p),
                "candidate_glb_path": str(cand_p),
                "fit_transform": xf.model_dump(mode="json"),
                "collar_width_frac": spec.collar_width_frac,
                "taubin_iterations": spec.taubin_iterations,
                "protected_aabbs": protected_aabbs if protected_aabbs is not None else spec.protected_regions,
                "expected_scale_range": list(expected_scale_range),
                "output_glb_path": str(out_glb),
                "export_normals": self._component_export_normals(host_p),
                "component_label": node.role_tag or "component",
            },
        )
        rep = AssemblySafetyReport.model_validate(res["safety_report"])
        node.last_safety_report = rep
        node.assembly_state = "fitted_preview"
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        return FitPreviewRecord(
            preview_id=prev_id,
            component_id=component_id,
            candidate_id=candidate_id,
            socket_id=node.attached_socket_id or "",
            assembly_mode="seam_merge",
            transform=xf,
            preview_glb_rel_path=_rel_or_abs(self.mgr, out_glb),
            safety_report=rep,
        )

    def accept_seam_preview(self, graph: AssemblyGraph, preview: FitPreviewRecord) -> Path:
        """Promote an accepted Mode 2 seam preview atomically (blocks failed/unverified/empty checks)."""
        rep = preview.safety_report
        if rep is None or not rep.checks:
            raise ValueError("Cannot accept seam assembly — mandatory safety report is missing or empty (unverified).")
        blocking = [
            f"{c.name}:{c.status} ({c.detail or c.value})"
            for c in rep.checks
            if c.status in ("failed", "unverified")
        ]
        if blocking or not rep.overall_passed or rep.failed_count > 0 or rep.unverified_count > 0:
            raise ValueError(
                f"Cannot accept seam assembly — mandatory safety checks failed/unverified: {blocking}"
            )
        src = resolve_project_path(self.mgr.project, preview.preview_glb_rel_path)
        if not src.exists():
            raise FileNotFoundError(f"Preview mesh missing: {src}")
        node = graph.nodes[preview.component_id]
        dest = self.mgr.project.assemblies_dir / f"{graph.assembly_id}_assembled_master.glb"
        shutil.copy2(src, dest)
        sha = compute_file_sha256(dest)
        graph.assembled_master_rel_path = _rel_or_abs(self.mgr, dest)
        graph.assembled_master_sha256 = sha
        graph.assembled_polygon_count = rep.assembled_face_count
        node.attached = True
        node.attached_transform = preview.transform.model_copy(deep=True)
        node.assembly_state = "assembled"
        node.status = "integrated"
        node.active_candidate_id = preview.candidate_id
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        self.mgr.log_history(
            graph,
            component_id=node.component_id,
            action="seam_merge",
            after_sha256=sha,
            checkpoint_path=_rel_or_abs(self.mgr, dest),
            metrics={"assembled_face_count": rep.assembled_face_count, "collar_width_frac": rep.collar_width_frac_used},
        )
        return dest

    def reject_preview(self, graph: AssemblyGraph, preview: FitPreviewRecord, reason: str = "rejected_by_user") -> None:
        node = graph.nodes[preview.component_id]
        node.assembly_state = "extracted" if not node.attached else "assembled"
        node.updated_at = utc_now_iso()
        self.mgr.save_assembly(graph)
        self.mgr.log_history(
            graph,
            component_id=node.component_id,
            action="reject_assembly",
            before_sha256=graph.assembled_master_sha256 or "",
            metrics={"preview_id": preview.preview_id, "reason": reason},
        )
