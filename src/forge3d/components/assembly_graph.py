"""Persistent Universal Component Workspace Manager (atomic JSON + SQLite WAL).

Never modifies original full-asset raw meshes or user-supplied reference originals.
Tracks independent UV/material/texture identity per ComponentNode so future Phase 5
component replacements never invalidate unrelated sibling textures.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from forge3d.components.schemas import (
    AssemblyGraph,
    AssemblyMode,
    AttachmentSocket,
    BoundaryMetrics,
    ComponentCandidateRecord,
    ComponentNode,
    ComponentVersionRecord,
    FloatingComponentAudit,
    RegionCutSpec,
    Transform3D,
)
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import new_id, utc_now_iso
from forge3d.generation.validator import validate_generated_mesh
from forge3d.project.exporter import sanitize_filename
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)


def _rel_or_abs(project: ProjectManager, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project.root_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def resolve_project_path(project: ProjectManager, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (project.root_dir / p).resolve()


class ComponentWorkspaceManager:
    """Manages an AssemblyGraph inside a Forge3D ProjectManager."""

    def __init__(self, project: ProjectManager) -> None:
        self.project = project
        self.project.assemblies_dir.mkdir(parents=True, exist_ok=True)
        self.project.components_dir.mkdir(parents=True, exist_ok=True)
        self.project.textures_dir.mkdir(parents=True, exist_ok=True)

    def component_dir(self, component_id: str) -> Path:
        return self.project.components_dir / sanitize_filename(component_id)

    def ensure_component_dirs(self, component_id: str) -> dict[str, Path]:
        base = self.component_dir(component_id)
        dirs = {
            "base": base,
            "raw": base / "raw",
            "working": base / "working",
            "refs_auto": base / "refs" / "auto_crop",
            "refs_dedicated": base / "refs" / "dedicated",
            "candidates": base / "candidates",
            "checkpoints": base / "checkpoints",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    def assembly_json_path(self, assembly_id: str) -> Path:
        return self.project.assemblies_dir / f"{sanitize_filename(assembly_id)}.json"

    def init_or_load_assembly(
        self,
        source_mesh_path: str | Path | None = None,
        *,
        name: str | None = None,
    ) -> AssemblyGraph:
        """Load the latest persisted AssemblyGraph for this project or initialize a new one."""
        rows = self.project.db.list_assemblies(limit=10)
        if rows:
            gp = resolve_project_path(self.project, rows[0]["graph_json_path"]) if rows[0].get("graph_json_path") else None
            if gp is not None and gp.exists():
                return self.load_assembly(gp)
        # Fallback: scan assemblies/ directory
        json_files = sorted(self.project.assemblies_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for jf in json_files:
            try:
                return self.load_assembly(jf)
            except Exception as exc:
                logger.warning("Skipping unreadable assembly snapshot %s: %s", jf, exc)

        # Create new assembly rooted at the project's active mesh (immutable source reference)
        if source_mesh_path is not None:
            src_path = Path(source_mesh_path).resolve()
        elif self.project.metadata.active_model_rel_path:
            src_path = resolve_project_path(self.project, self.project.metadata.active_model_rel_path)
        else:
            src_path = None

        src_rel = ""
        src_sha = ""
        if src_path is not None and src_path.exists():
            src_rel = _rel_or_abs(self.project, src_path)
            src_sha = compute_file_sha256(src_path)

        asm_id = new_id("asm")
        root_id = new_id("comp")
        asm_name = name or self.project.metadata.name or "Untitled Assembly"

        root_node = ComponentNode(
            component_id=root_id,
            name=f"{asm_name} (Base Asset)",
            role_tag="root_asset",
            parent_component_id=None,
            attached_socket_id=None,
            assembly_mode="root",
            source_type="imported",
            raw_mesh_rel_path=src_rel,
            raw_sha256=src_sha,
            active_mesh_rel_path=src_rel,
            active_sha256=src_sha,
            status="draft",
            locked=False,
        )
        graph = AssemblyGraph(
            assembly_id=asm_id,
            name=asm_name,
            asset_category=self.project.metadata.asset_category.value,
            asset_tags=list(self.project.metadata.asset_tags),
            root_component_id=root_id,
            original_source_rel_path=src_rel,
            original_source_sha256=src_sha,
            nodes={root_id: root_node},
            sockets={},
        )
        self.save_assembly(graph)
        return graph

    def load_assembly(self, json_path: str | Path) -> AssemblyGraph:
        p = Path(json_path)
        bak = p.with_suffix(".json.bak")
        last_err: Exception | None = None
        for cand in (p, bak):
            if not cand.exists():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                return AssemblyGraph.model_validate(raw)
            except Exception as exc:
                last_err = exc
        raise FileNotFoundError(f"Could not load AssemblyGraph from {p}: {last_err}")

    def save_assembly(self, graph: AssemblyGraph) -> Path:
        """Persist AssemblyGraph atomically to JSON and synchronize SQLite WAL tables."""
        graph.updated_at = utc_now_iso()
        out_path = self.assembly_json_path(graph.assembly_id)
        atomic_write_text(out_path, json.dumps(graph.model_dump(mode="json"), indent=2), keep_backup=True)

        self.project.db.upsert_assembly(
            {
                "id": graph.assembly_id,
                "name": graph.name,
                "asset_category": graph.asset_category,
                "root_component_id": graph.root_component_id,
                "active_variants_json": json.dumps(graph.active_variants),
                "merged_cache_path": graph.merged_cache_rel_path or "",
                "merged_cache_sha256": graph.merged_cache_sha256 or "",
                "graph_json_path": _rel_or_abs(self.project, out_path),
                "created_at": graph.created_at,
                "updated_at": graph.updated_at,
            }
        )
        for node in graph.nodes.values():
            self.project.db.upsert_component(
                {
                    "id": node.component_id,
                    "assembly_id": graph.assembly_id,
                    "name": node.name,
                    "role_tag": node.role_tag,
                    "parent_component_id": node.parent_component_id or "",
                    "attached_socket_id": node.attached_socket_id or "",
                    "assembly_mode": node.assembly_mode,
                    "source_type": node.source_type,
                    "raw_mesh_path": node.raw_mesh_rel_path,
                    "raw_sha256": node.raw_sha256,
                    "active_mesh_path": node.active_mesh_rel_path,
                    "active_sha256": node.active_sha256,
                    "variant_group": node.variant_group or "",
                    "status": node.status,
                    "locked": node.locked,
                    "metadata_json": json.dumps(
                        {
                            "uv_space_id": node.uv_space_id,
                            "independent_uv_space": node.independent_uv_space,
                            "material_slot_ids": node.material_slot_ids,
                            "texture_set_ids": node.texture_set_ids,
                            "bake_source_sha256": node.bake_source_sha256,
                            "active_candidate_id": node.active_candidate_id,
                            "visible": node.visible,
                            "isolated": node.isolated,
                            "notes": node.notes,
                        }
                    ),
                    "created_at": node.created_at,
                    "updated_at": node.updated_at,
                }
            )
        for sock in graph.sockets.values():
            self.project.db.upsert_component_socket(
                {
                    "id": sock.socket_id,
                    "owner_component_id": sock.owner_component_id,
                    "name": sock.name,
                    "transform_json": json.dumps(sock.local_transform.model_dump(mode="json")),
                    "interface_radius": sock.interface_radius,
                    "interface_normal_json": json.dumps(sock.interface_normal),
                    "compatibility_tags_json": json.dumps(sock.compatibility_tags),
                    "attachment_mode": sock.attachment_mode,
                    "rig_bone_hint": sock.rig_bone_hint or "",
                    "created_at": sock.created_at,
                }
            )
        return out_path

    def log_history(
        self,
        graph: AssemblyGraph,
        *,
        component_id: str,
        action: str,
        before_sha256: str = "",
        after_sha256: str = "",
        checkpoint_path: str = "",
        metrics: dict[str, Any] | None = None,
        approval_source: str = "user",
    ) -> None:
        self.project.db.add_component_history(
            {
                "id": new_id("chist"),
                "component_id": component_id,
                "assembly_id": graph.assembly_id,
                "action": action,
                "before_sha256": before_sha256,
                "after_sha256": after_sha256,
                "checkpoint_path": checkpoint_path,
                "metrics_json": json.dumps(metrics or {}),
                "approval_source": approval_source,
            }
        )

    def verify_original_intact(self, graph: AssemblyGraph) -> tuple[bool, str, str]:
        """Recompute SHA-256 of the immutable original source asset."""
        if not graph.original_source_rel_path or not graph.original_source_sha256:
            return (True, "", "")
        src = resolve_project_path(self.project, graph.original_source_rel_path)
        if not src.exists():
            return (False, graph.original_source_sha256, "MISSING")
        actual = compute_file_sha256(src)
        return (actual == graph.original_source_sha256, graph.original_source_sha256, actual)

    def record_extraction(
        self,
        graph: AssemblyGraph,
        *,
        component_name: str,
        role_tag: str,
        assembly_mode: AssemblyMode,
        cut_spec: RegionCutSpec,
        extracted_glb_path: Path,
        trimmed_base_glb_path: Path,
        socket_name: str,
        socket_origin_blender: list[float],
        socket_normal_blender: list[float],
        interface_radius: float,
        compatibility_tags: list[str] | None = None,
        rig_bone_hint: str | None = None,
        extracted_boundary: BoundaryMetrics | None = None,
        base_boundary: BoundaryMetrics | None = None,
        floating_audit: list[FloatingComponentAudit] | None = None,
        metrics: dict[str, Any] | None = None,
        component_id: str | None = None,
    ) -> tuple[ComponentNode, AttachmentSocket]:
        """Register an extracted component, its trimmed base working copy, and an AttachmentSocket."""
        comp_id = component_id or new_id("comp")
        dirs = self.ensure_component_dirs(comp_id)
        root_node = graph.nodes[graph.root_component_id]

        # Copy extracted component into immutable raw/ + mutable working/
        raw_dest = dirs["raw"] / f"{sanitize_filename(component_name)}_extracted_raw.glb"
        work_dest = dirs["working"] / f"{sanitize_filename(component_name)}_active.glb"
        if extracted_glb_path.resolve() != raw_dest.resolve():
            shutil.copy2(extracted_glb_path, raw_dest)
        shutil.copy2(raw_dest, work_dest)
        raw_sha = compute_file_sha256(raw_dest)

        # Copy trimmed base into root working directory (NEVER overwrite root raw_mesh_rel_path!)
        root_dirs = self.ensure_component_dirs(root_node.component_id)
        base_dest = root_dirs["working"] / f"trimmed_base_{comp_id[-6:]}.glb"
        if trimmed_base_glb_path.resolve() != base_dest.resolve():
            shutil.copy2(trimmed_base_glb_path, base_dest)
        base_before_sha = root_node.active_sha256
        base_after_sha = compute_file_sha256(base_dest)
        root_node.active_mesh_rel_path = _rel_or_abs(self.project, base_dest)
        root_node.active_sha256 = base_after_sha
        root_node.boundary_metrics = base_boundary
        root_node.updated_at = utc_now_iso()

        attach_mode = "rigid_socket" if assembly_mode == "rigid_socket" else "seam_merge"
        sock = AttachmentSocket(
            owner_component_id=root_node.component_id,
            name=socket_name or f"{sanitize_filename(component_name)}_mount",
            local_transform=Transform3D(position=[float(x) for x in socket_origin_blender]),
            interface_radius=float(interface_radius),
            interface_normal=[float(x) for x in socket_normal_blender],
            compatibility_tags=list(compatibility_tags or [role_tag]),
            attachment_mode=attach_mode,
            rig_bone_hint=rig_bone_hint,
            boundary_metrics=base_boundary,
        )
        graph.sockets[sock.socket_id] = sock

        # Also record extracted original as Candidate 0 for side-by-side comparison
        orig_cand = ComponentCandidateRecord(
            component_id=comp_id,
            label=f"Original Extracted ({component_name})",
            source_type="extracted_original",
            raw_mesh_rel_path=_rel_or_abs(self.project, raw_dest),
            raw_sha256=raw_sha,
            working_mesh_rel_path=_rel_or_abs(self.project, work_dest),
            working_sha256=raw_sha,
            reference_provenance_summary="Extracted from original base asset",
            vertex_count=int((extracted_boundary.total_vertex_count if extracted_boundary else 0)),
            triangle_count=int((extracted_boundary.total_face_count if extracted_boundary else 0)),
            boundary_metrics=extracted_boundary,
            floating_audit=list(floating_audit or []),
        )
        node = ComponentNode(
            component_id=comp_id,
            name=component_name,
            role_tag=role_tag or sanitize_filename(component_name),
            parent_component_id=root_node.component_id,
            attached_socket_id=sock.socket_id,
            assembly_mode=assembly_mode,
            source_type="extracted",
            raw_mesh_rel_path=_rel_or_abs(self.project, raw_dest),
            raw_sha256=raw_sha,
            active_mesh_rel_path=_rel_or_abs(self.project, work_dest),
            active_sha256=raw_sha,
            candidates=[orig_cand],
            active_candidate_id=orig_cand.candidate_id,
            cut_spec=cut_spec,
            boundary_metrics=extracted_boundary,
            local_transform=Transform3D(position=[float(x) for x in socket_origin_blender]),
            variant_group=role_tag or sanitize_filename(component_name),
            status="draft",
        )
        graph.nodes[comp_id] = node

        # Initial version snapshot
        self._snapshot_version(node, label="Initial Extracted", notes="Non-destructive extraction from base asset.")
        self.save_assembly(graph)
        self.log_history(
            graph,
            component_id=comp_id,
            action="extract",
            before_sha256=base_before_sha,
            after_sha256=raw_sha,
            metrics=metrics or {},
        )
        return node, sock

    def import_external_candidate(
        self,
        graph: AssemblyGraph,
        component_id: str,
        external_glb_path: str | Path,
        *,
        label: str = "",
        notes: str = "",
    ) -> ComponentCandidateRecord:
        """Import an external mesh file non-destructively as a candidate for a component."""
        node = graph.nodes[component_id]
        src = Path(external_glb_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"External component mesh not found: {src}")

        dirs = self.ensure_component_dirs(component_id)
        cand_id = new_id("ccand")
        dest_raw = dirs["candidates"] / f"{cand_id}_{sanitize_filename(src.stem)}{src.suffix.lower()}"
        shutil.copy2(src, dest_raw)
        sha = compute_file_sha256(dest_raw)
        report = validate_generated_mesh(dest_raw)

        cand = ComponentCandidateRecord(
            candidate_id=cand_id,
            component_id=component_id,
            label=label or f"Imported: {src.stem}",
            source_type="imported_external",
            raw_mesh_rel_path=_rel_or_abs(self.project, dest_raw),
            raw_sha256=sha,
            working_mesh_rel_path=_rel_or_abs(self.project, dest_raw),
            working_sha256=sha,
            reference_provenance_summary="Imported external mesh",
            vertex_count=report.vertex_count,
            triangle_count=report.triangle_count,
            validation_json=json.dumps(report.model_dump(mode="json")),
            notes=notes,
        )
        node.candidates.append(cand)
        node.updated_at = utc_now_iso()
        self.save_assembly(graph)
        self.log_history(
            graph,
            component_id=component_id,
            action="import_candidate",
            before_sha256=node.active_sha256,
            after_sha256=sha,
            metrics={"vertex_count": report.vertex_count, "triangle_count": report.triangle_count},
        )
        return cand

    def set_active_candidate(
        self,
        graph: AssemblyGraph,
        component_id: str,
        candidate_id: str,
    ) -> ComponentNode:
        """Select a candidate as active for this component without touching sibling metadata/textures."""
        node = graph.nodes[component_id]
        match = next((c for c in node.candidates if c.candidate_id == candidate_id), None)
        if match is None:
            raise KeyError(f"Candidate '{candidate_id}' not found on component '{component_id}'.")

        before_sha = node.active_sha256
        src_rel = match.cleaned_working_rel_path or match.working_mesh_rel_path or match.raw_mesh_rel_path
        src_abs = resolve_project_path(self.project, src_rel)
        dirs = self.ensure_component_dirs(component_id)
        active_dest = dirs["working"] / f"{sanitize_filename(node.name)}_active{src_abs.suffix.lower()}"
        if src_abs.resolve() != active_dest.resolve():
            shutil.copy2(src_abs, active_dest)
        after_sha = compute_file_sha256(active_dest)

        node.active_candidate_id = candidate_id
        node.active_mesh_rel_path = _rel_or_abs(self.project, active_dest)
        node.active_sha256 = after_sha
        node.active_variant_id = candidate_id
        node.bake_source_sha256 = after_sha
        if node.variant_group:
            graph.active_variants[node.variant_group] = candidate_id
        node.updated_at = utc_now_iso()
        self.save_assembly(graph)
        self.log_history(
            graph,
            component_id=component_id,
            action="variant_swap",
            before_sha256=before_sha,
            after_sha256=after_sha,
            metrics={"candidate_id": candidate_id, "label": match.label},
        )
        return node

    def _snapshot_version(
        self,
        node: ComponentNode,
        *,
        label: str,
        notes: str = "",
    ) -> ComponentVersionRecord:
        if not node.active_mesh_rel_path:
            raise ValueError(f"Component '{node.name}' has no active mesh to version.")
        src = resolve_project_path(self.project, node.active_mesh_rel_path)
        dirs = self.ensure_component_dirs(node.component_id)
        ver_id = new_id("cver")
        dest = dirs["checkpoints"] / f"{ver_id}_{sanitize_filename(label)}{src.suffix.lower()}"
        shutil.copy2(src, dest)
        sha = compute_file_sha256(dest)
        ver = ComponentVersionRecord(
            version_id=ver_id,
            component_id=node.component_id,
            label=label,
            mesh_rel_path=_rel_or_abs(self.project, dest),
            mesh_sha256=sha,
            active_candidate_id=node.active_candidate_id,
            notes=notes,
        )
        node.versions.append(ver)
        node.updated_at = utc_now_iso()
        return ver

    def save_component_version(
        self,
        graph: AssemblyGraph,
        component_id: str,
        label: str,
        notes: str = "",
    ) -> ComponentVersionRecord:
        node = graph.nodes[component_id]
        ver = self._snapshot_version(node, label=label, notes=notes)
        self.save_assembly(graph)
        self.log_history(
            graph,
            component_id=component_id,
            action="save_version",
            before_sha256=node.active_sha256,
            after_sha256=ver.mesh_sha256,
            checkpoint_path=ver.mesh_rel_path,
            metrics={"version_id": ver.version_id, "label": label},
        )
        return ver

    def reopen_component_version(
        self,
        graph: AssemblyGraph,
        component_id: str,
        version_id: str,
    ) -> ComponentNode:
        node = graph.nodes[component_id]
        ver = next((v for v in node.versions if v.version_id == version_id), None)
        if ver is None:
            raise KeyError(f"Version '{version_id}' not found on component '{component_id}'.")
        src = resolve_project_path(self.project, ver.mesh_rel_path)
        if not src.exists():
            raise FileNotFoundError(f"Saved version file missing: {src}")
        actual = compute_file_sha256(src)
        if ver.mesh_sha256 and actual != ver.mesh_sha256:
            raise ValueError(f"Version integrity check failed for {ver.version_id}: expected {ver.mesh_sha256}, got {actual}")

        before_sha = node.active_sha256
        dirs = self.ensure_component_dirs(component_id)
        active_dest = dirs["working"] / f"{sanitize_filename(node.name)}_active{src.suffix.lower()}"
        shutil.copy2(src, active_dest)
        node.active_mesh_rel_path = _rel_or_abs(self.project, active_dest)
        node.active_sha256 = actual
        node.active_candidate_id = ver.active_candidate_id
        node.updated_at = utc_now_iso()
        self.save_assembly(graph)
        self.log_history(
            graph,
            component_id=component_id,
            action="restore",
            before_sha256=before_sha,
            after_sha256=actual,
            checkpoint_path=ver.mesh_rel_path,
            metrics={"version_id": ver.version_id, "label": ver.label},
        )
        return node

    def toggle_visibility(self, graph: AssemblyGraph, component_id: str, visible: bool) -> None:
        node = graph.nodes[component_id]
        node.visible = bool(visible)
        node.isolated = False
        node.updated_at = utc_now_iso()
        self.save_assembly(graph)

    def isolate_component(self, graph: AssemblyGraph, component_id: str) -> None:
        for cid, node in graph.nodes.items():
            is_target = cid == component_id
            node.visible = is_target
            node.isolated = is_target
            node.updated_at = utc_now_iso()
        self.save_assembly(graph)

    def restore_all_visibility(self, graph: AssemblyGraph) -> None:
        for node in graph.nodes.values():
            node.visible = True
            node.isolated = False
            node.updated_at = utc_now_iso()
        self.save_assembly(graph)


def _norm_tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text or ""))
    stop = {"the", "and", "of", "part", "mesh", "node", "comp", "component", "obj"}
    return {t for t in cleaned.split() if t and t not in stop}


def _collect_descendants(graph: AssemblyGraph, component_id: str) -> list[str]:
    out = [component_id]
    stack = [component_id]
    seen = {component_id}
    while stack:
        cur = stack.pop()
        for cid, node in graph.nodes.items():
            if cid not in seen and node.parent_component_id == cur:
                seen.add(cid)
                out.append(cid)
                stack.append(cid)
    return out


def resolve_component_glb_nodes(
    graph: AssemblyGraph,
    component_id: str,
    available_submesh_names: list[str] | set[str],
    *,
    include_descendants: bool = False,
) -> set[str]:
    """Map an AssemblyGraph component (and optional descendants) to exact GLB submesh node names.

    Uses explicit `node.glb_node_names` when populated; falls back deterministically to token
    matching against `available_submesh_names` for legacy assemblies (e.g. pre-D13 JSONs).
    """
    avail = list(available_submesh_names)
    avail_set = set(avail)
    cids = _collect_descendants(graph, component_id) if include_descendants else [component_id]
    matched: set[str] = set()

    for cid in cids:
        node = graph.nodes.get(cid)
        if node is None:
            continue
        if node.glb_node_names:
            explicit = {n for n in node.glb_node_names if n in avail_set}
            if explicit:
                matched.update(explicit)
                continue
        # Legacy deterministic token match
        name_slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in node.name).strip("_")
        role_slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in node.role_tag).strip("_")
        name_toks = _norm_tokens(node.name)
        role_toks = _norm_tokens(node.role_tag)
        best_score = 0
        best_names: list[str] = []
        for sname in avail:
            sl = sname.lower()
            stoks = _norm_tokens(sname)
            score = 0
            if name_slug and (sl == name_slug or sl.endswith("_" + name_slug)):
                score = 100
            elif role_slug and (sl == role_slug or sl.endswith("_" + role_slug)):
                score = 80
            elif name_toks and name_toks.issubset(stoks):
                score = 60 + len(name_toks)
            elif name_toks and stoks:
                inter = len(name_toks & stoks)
                if inter > 0:
                    score = 20 + inter * 5
            elif role_toks and stoks:
                inter = len(role_toks & stoks)
                if inter > 0:
                    score = 10 + inter * 5
            if score > best_score:
                best_score = score
                best_names = [sname]
            elif score > 0 and score == best_score:
                best_names.append(sname)
        if best_score >= 20:
            matched.update(best_names)
    return matched


def resolve_component_for_glb_node(
    graph: AssemblyGraph,
    glb_node_name: str,
    available_submesh_names: list[str] | set[str],
) -> str | None:
    """Inverse lookup: return the ComponentNode ID owning `glb_node_name`, if any."""
    target = str(glb_node_name)
    for cid, node in graph.nodes.items():
        if node.glb_node_names and target in node.glb_node_names:
            return cid
    best_cid: str | None = None
    best_count = 10**9
    for cid in graph.nodes:
        owned = resolve_component_glb_nodes(graph, cid, available_submesh_names, include_descendants=False)
        if target in owned and len(owned) < best_count:
            best_count = len(owned)
            best_cid = cid
    return best_cid
