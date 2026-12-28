"""Reusable local Component Library manager (H:\\Forge3D\\ComponentLibrary).

Stores approved independent components immutably with SHA-256 verification, metadata,
attachment points, articulation specs, and optional thumbnails. Instantiating into a
project ALWAYS deep-copies the mesh so the library asset can never be mutated unexpectedly.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from forge3d.components.assembly_graph import ComponentWorkspaceManager
from forge3d.components.schemas import (
    AssemblyGraph,
    ComponentMaterialProfile,
    ComponentNode,
    LibraryComponentMetadata,
    Transform3D,
)
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import new_id, utc_now_iso
from forge3d.project.manager import ProjectManager
from forge3d.refinement.sandbox import compute_file_sha256

logger = logging.getLogger(__name__)

DEFAULT_LIBRARY_ROOT = Path(r"H:\Forge3D\ComponentLibrary")


def _safe_slug(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in name.strip())
    return cleaned.strip("_")[:48] or "component"


def _non_overwriting_path(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suf = dest.suffix
    i = 2
    while True:
        cand = dest.with_name(f"{stem}_v{i:02d}{suf}")
        if not cand.exists():
            return cand
        i += 1


class ComponentLibraryManager:
    """Manages immutable reusable 3D components shared across Forge3D projects."""

    def __init__(self, library_root: Path | str = DEFAULT_LIBRARY_ROOT) -> None:
        self.root = Path(library_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, entry_id: str) -> Path:
        return self.root / entry_id

    def save_component(
        self,
        mesh_path: str | Path,
        metadata: LibraryComponentMetadata,
        *,
        thumbnail_path: str | Path | None = None,
    ) -> LibraryComponentMetadata:
        src = Path(mesh_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Component mesh not found: {src}")

        eid = metadata.entry_id or f"{_safe_slug(metadata.name)}_{new_id('lc')[-6:]}"
        edir = self._entry_dir(eid)
        edir.mkdir(parents=True, exist_ok=True)

        dst_mesh = edir / f"{_safe_slug(metadata.name)}{src.suffix.lower()}"
        shutil.copy2(src, dst_mesh)
        sha = compute_file_sha256(dst_mesh)

        thumb_rel = ""
        if thumbnail_path is not None and Path(thumbnail_path).exists():
            tp = Path(thumbnail_path).resolve()
            dst_thumb = edir / f"thumbnail{tp.suffix.lower()}"
            shutil.copy2(tp, dst_thumb)
            thumb_rel = dst_thumb.name

        meta_saved = metadata.model_copy(
            update={
                "entry_id": eid,
                "source_sha256": sha,
                "mesh_rel_path": dst_mesh.name,
                "thumbnail_rel_path": thumb_rel,
            }
        )
        atomic_write_text(
            edir / "metadata.json",
            json.dumps(meta_saved.model_dump(mode="json"), indent=2),
            keep_backup=False,
        )
        logger.info("Saved reusable component '%s' (%s) to %s", meta_saved.name, eid, edir)
        return meta_saved

    def list_components(
        self,
        *,
        category: str | None = None,
        role_tag: str | None = None,
    ) -> list[LibraryComponentMetadata]:
        results: list[LibraryComponentMetadata] = []
        if not self.root.exists():
            return results
        for mp in sorted(self.root.glob("*/metadata.json")):
            try:
                meta = LibraryComponentMetadata.model_validate_json(mp.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Skipping invalid library metadata %s: %s", mp, exc)
                continue
            if category and meta.category.lower() != category.lower():
                continue
            if role_tag and meta.role_tag.lower() != role_tag.lower():
                continue
            results.append(meta)
        return results

    def search_components(
        self,
        query: str = "",
        *,
        category: str | None = None,
        role_tag: str | None = None,
        tag: str | None = None,
    ) -> list[LibraryComponentMetadata]:
        """Filter library entries by free-text query, category, role tag, or tag."""
        q = query.strip().lower()
        t = (tag or "").strip().lower()
        out: list[LibraryComponentMetadata] = []
        for meta in self.list_components(category=category, role_tag=role_tag):
            if t and not any(t in tg.lower() for tg in meta.tags):
                continue
            if q:
                hay = " ".join([meta.name, meta.role_tag, meta.category, meta.variant_label, meta.notes, " ".join(meta.tags)]).lower()
                if q not in hay:
                    continue
            out.append(meta)
        return out

    def create_variant(
        self,
        base_entry_id: str,
        mesh_path: str | Path,
        *,
        variant_label: str,
        notes: str = "",
        tags: list[str] | None = None,
    ) -> LibraryComponentMetadata:
        """Save a new variant linked to an existing immutable library component."""
        base = self.get_component(base_entry_id)
        meta = base.model_copy(
            update={
                "entry_id": f"{_safe_slug(base.name)}_{_safe_slug(variant_label)}_{new_id('lv')[-5:]}",
                "name": f"{base.name} ({variant_label})",
                "variant_of_id": base.entry_id,
                "variant_label": variant_label,
                "version": "1.0.0",
                "tags": list(dict.fromkeys(list(base.tags) + list(tags or []) + [variant_label.lower()])),
                "notes": notes or f"Variant '{variant_label}' derived from {base.entry_id}.",
                "created_at": utc_now_iso(),
            }
        )
        return self.save_component(mesh_path, meta)

    def list_variants(self, entry_id: str) -> list[LibraryComponentMetadata]:
        return [m for m in self.list_components() if m.variant_of_id == entry_id]

    def save_component_version(
        self,
        entry_id: str,
        new_mesh_path: str | Path,
        *,
        version_label: str,
        notes: str = "",
    ) -> LibraryComponentMetadata:
        """Archive the previous version immutably and record a new version on the library entry."""
        meta = self.get_component(entry_id)
        edir = self._entry_dir(entry_id)
        old_mesh = edir / meta.mesh_rel_path
        hist = list(meta.version_history)
        ver_dir = edir / "versions"
        ver_dir.mkdir(parents=True, exist_ok=True)
        if old_mesh.exists():
            arch = ver_dir / f"v_{_safe_slug(meta.version)}_{old_mesh.name}"
            if not arch.exists():
                shutil.copy2(old_mesh, arch)
            hist.append({
                "version": meta.version,
                "mesh_rel_path": f"versions/{arch.name}",
                "sha256": meta.source_sha256,
                "notes": "Archived prior version",
                "created_at": utc_now_iso(),
            })
        src = Path(new_mesh_path).resolve()
        dst = edir / f"{_safe_slug(meta.name)}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        new_sha = compute_file_sha256(dst)
        updated = meta.model_copy(
            update={
                "version": version_label,
                "mesh_rel_path": dst.name,
                "source_sha256": new_sha,
                "version_history": hist,
                "notes": notes or meta.notes,
            }
        )
        atomic_write_text(edir / "metadata.json", json.dumps(updated.model_dump(mode="json"), indent=2), keep_backup=False)
        return updated

    def validate_replacement_compatibility(
        self,
        entry_id: str,
        target_node: ComponentNode,
    ) -> dict[str, Any]:
        """Check attachment/role compatibility and dimension ratio before replacing a component."""
        meta = self.get_component(entry_id)
        issues: list[str] = []
        role_ok = (meta.role_tag.lower() == target_node.role_tag.lower()) or (
            meta.role_tag.lower() in ("custom", "other")
        )
        if not role_ok:
            issues.append(f"Role mismatch: library '{meta.role_tag}' vs target '{target_node.role_tag}'.")
        if meta.compatible_attachment_types and target_node.relationship_kind not in meta.compatible_attachment_types:
            issues.append(
                f"Attachment mode mismatch: '{target_node.relationship_kind}' not in {meta.compatible_attachment_types}."
            )
        dim_ratio = 1.0
        if target_node.dimensions_blender and max(target_node.dimensions_blender) > 1e-4 and max(meta.dimensions_blender) > 1e-4:
            dim_ratio = max(target_node.dimensions_blender) / max(meta.dimensions_blender)
            if dim_ratio > 3.5 or dim_ratio < 0.28:
                issues.append(f"Large dimension ratio ({dim_ratio:.2f}x); automatic rescaling will be applied.")
        return {
            "compatible": role_ok,
            "warnings": issues,
            "dimension_scale_factor": round(float(dim_ratio), 4),
            "library_entry_id": entry_id,
            "target_component_id": target_node.component_id,
        }

    def make_instance_unique(self, project: ProjectManager, graph: AssemblyGraph, component_id: str) -> ComponentNode:
        """Mark one linked component instance unique so edits/replacements do not affect siblings."""
        node = graph.nodes[component_id]
        node.is_unique_override = True
        node.instance_of_component_id = None
        node.shared_definition_id = f"unique_{component_id}"
        node.updated_at = utc_now_iso()
        ComponentWorkspaceManager(project).save_assembly(graph)
        return node

    def replace_matching_instances(
        self,
        entry_id: str,
        project: ProjectManager,
        graph: AssemblyGraph,
        *,
        role_tag: str,
        parent_component_id: str | None = None,
    ) -> list[str]:
        """Replace all compatible instances matching `role_tag` (optionally scoped to one parent subtree)."""
        targets: list[str] = []
        allowed_ids: set[str] | None = None
        if parent_component_id:
            allowed_ids = {parent_component_id}
            changed = True
            while changed:
                changed = False
                for nid, nd in graph.nodes.items():
                    if nd.parent_component_id in allowed_ids and nid not in allowed_ids:
                        allowed_ids.add(nid)
                        changed = True
        for nid, nd in graph.nodes.items():
            if nd.role_tag.lower() != role_tag.lower():
                continue
            if nd.is_unique_override or nd.locked:
                continue
            if allowed_ids is not None and nid not in allowed_ids:
                continue
            self.instantiate_into_project(entry_id, project, graph, replace_component_id=nid)
            targets.append(nid)
        return targets

    def get_component(self, entry_id: str) -> LibraryComponentMetadata:
        mp = self._entry_dir(entry_id) / "metadata.json"
        if not mp.exists():
            raise FileNotFoundError(f"Library component not found: {entry_id}")
        return LibraryComponentMetadata.model_validate_json(mp.read_text(encoding="utf-8"))

    def resolve_mesh_path(self, entry_id: str) -> Path:
        meta = self.get_component(entry_id)
        p = self._entry_dir(entry_id) / meta.mesh_rel_path
        if not p.exists():
            raise FileNotFoundError(f"Library component mesh missing: {p}")
        return p

    def resolve_thumbnail_path(self, entry_id: str) -> Path | None:
        meta = self.get_component(entry_id)
        if not meta.thumbnail_rel_path:
            return None
        p = self._entry_dir(entry_id) / meta.thumbnail_rel_path
        return p if p.exists() else None

    def verify_entry_integrity(self, entry_id: str) -> bool:
        meta = self.get_component(entry_id)
        mesh_p = self.resolve_mesh_path(entry_id)
        return compute_file_sha256(mesh_p) == meta.source_sha256

    def export_component_standalone(self, entry_id: str, dest_path: str | Path) -> Path:
        src = self.resolve_mesh_path(entry_id)
        dst = _non_overwriting_path(Path(dest_path).resolve())
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    def instantiate_into_project(
        self,
        entry_id: str,
        project: ProjectManager,
        graph: AssemblyGraph,
        *,
        target_name: str = "",
        parent_component_id: str | None = None,
        socket_id: str | None = None,
        transform: Transform3D | None = None,
        material_override: ComponentMaterialProfile | None = None,
        replace_component_id: str | None = None,
    ) -> ComponentNode:
        """Deep-copy a library component into a project without ever modifying the library entry."""
        meta = self.get_component(entry_id)
        src_mesh = self.resolve_mesh_path(entry_id)
        mgr = ComponentWorkspaceManager(project)

        if replace_component_id and replace_component_id in graph.nodes:
            node = graph.nodes[replace_component_id]
            cid = replace_component_id
        else:
            cid = new_id("comp")
            node = ComponentNode(
                component_id=cid,
                name=target_name or meta.name,
                role_tag=meta.role_tag,
                parent_component_id=parent_component_id or graph.root_component_id or None,
                attached_socket_id=socket_id,
                assembly_mode="rigid_socket",
                source_type="imported",
            )
            graph.nodes[cid] = node

        dirs = mgr.ensure_component_dirs(cid)
        dst_raw = dirs["raw"] / f"{_safe_slug(node.name)}{src_mesh.suffix.lower()}"
        dst_work = dirs["working"] / f"{_safe_slug(node.name)}_active{src_mesh.suffix.lower()}"
        shutil.copy2(src_mesh, dst_raw)
        shutil.copy2(src_mesh, dst_work)
        sha = compute_file_sha256(dst_raw)

        node.raw_mesh_rel_path = str(dst_raw.resolve().relative_to(project.root_dir.resolve()))
        node.raw_sha256 = sha
        node.active_mesh_rel_path = str(dst_work.resolve().relative_to(project.root_dir.resolve()))
        node.active_sha256 = sha
        node.generation_method = "library_reuse"
        node.identification_provenance = "library_reused"
        node.library_source_id = meta.entry_id
        node.articulation = meta.articulation.model_copy(deep=True)
        if meta.compatible_relationships:
            node.relationship_kind = meta.compatible_relationships[0]
        if transform is not None:
            node.local_transform = transform.model_copy(deep=True)
        if material_override is not None:
            node.material_profile = material_override.model_copy(deep=True)
        node.status = "fitted"
        node.updated_at = utc_now_iso()

        mgr.save_assembly(graph)
        mgr.log_history(
            graph,
            component_id=cid,
            action="replace" if replace_component_id else "library_instantiate",
            after_sha256=sha,
            metrics={"library_entry_id": meta.entry_id, "library_name": meta.name},
        )
        return node
