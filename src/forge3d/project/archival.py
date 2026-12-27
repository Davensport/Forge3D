"""Reusable non-destructive project archival & permanent promotion service.

Copies a project (e.g. from a temporary validation directory) into permanent Forge3D
storage, relocates any externally referenced GLB/component/diagnostic files into the
destination project tree, rewrites all internal JSON & SQLite paths to project-relative
paths, verifies zero lingering temporary-folder references, writes SHA256_MANIFEST.json,
and confirms the promoted project opens cleanly through ProjectManager and
ComponentWorkspaceManager.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from forge3d.components.assembly_graph import ComponentWorkspaceManager, resolve_project_path
from forge3d.components.schemas import ComponentReferenceItem
from forge3d.config.settings import atomic_write_text
from forge3d.core.models import (
    AssetCategory,
    ReferenceImageItem,
    ReferenceSlotType,
    utc_now_iso,
)
from forge3d.inspection.schemas import ReferenceProvenance
from forge3d.project.exporter import sanitize_filename
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)

_SKIP_TOP_DIRS = {"logs", "renders", "__pycache__"}
_TEMP_MARKERS = (".gemini", "antigravity\\brain", "antigravity/brain", "scratch_projects")


class ArchivedFileRecord(BaseModel):
    rel_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    role: str = "project_file"
    source_path: str = ""


class ProjectArchivalReport(BaseModel):
    project_name: str
    source_project_dir: str
    dest_project_dir: str
    master_rel_path: str = ""
    master_sha256: str = ""
    file_count: int = 0
    external_files_relocated: list[str] = Field(default_factory=list)
    global_refs_copied: list[str] = Field(default_factory=list)
    component_refs_copied: list[str] = Field(default_factory=list)
    unresolved_external_refs: list[str] = Field(default_factory=list)
    lingering_temp_markers: list[str] = Field(default_factory=list)
    reopen_verified: bool = False
    all_assets_resolved: bool = False
    manifest_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_path_like_string(val: str) -> bool:
    if not isinstance(val, str) or len(val) < 4 or len(val) > 512:
        return False
    low = val.lower()
    if low.endswith((".glb", ".gltf", ".obj", ".stl", ".blend", ".png", ".jpg", ".jpeg", ".webp", ".json", ".exr")):
        return ("\\" in val or "/" in val or (len(val) > 2 and val[1] == ":"))
    return False


def _image_info(path: Path) -> tuple[int, int, bool]:
    try:
        with Image.open(path) as im:
            w, h = im.size
            has_alpha = im.mode in ("RGBA", "LA", "PA") or ("transparency" in im.info)
            return int(w), int(h), bool(has_alpha)
    except Exception:
        return 0, 0, False


def _copy_if_missing_or_different(src: Path, dst: Path) -> bool:
    """Copy src -> dst preserving metadata without overwriting differing destination files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size and compute_sha256(dst) == compute_sha256(src):
            return False
        raise FileExistsError(f"Refusing to overwrite differing destination file: {dst}")
    shutil.copy2(src, dst)
    if compute_sha256(src) != compute_sha256(dst):
        raise IOError(f"SHA-256 mismatch after copying {src} -> {dst}")
    return True


def _normalize_sep(p: Path, root: Path) -> str:
    return str(p.resolve().relative_to(root.resolve()))


def _rewrite_json_paths(
    obj: Any,
    *,
    src_root: Path,
    dst_root: Path,
    relocated_map: dict[str, str],
    context_comp_id: str | None,
    external_relocated: list[str],
    unresolved: list[str],
    source_records: dict[str, str],
) -> Any:
    """Recursively rewrite absolute/external file paths inside assembly JSON to project-relative paths."""
    if isinstance(obj, dict):
        # Track component_id if entering a ComponentNode dict
        cur_comp_id = str(obj.get("component_id")) if isinstance(obj.get("component_id"), str) else context_comp_id
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = _rewrite_json_paths(
                v,
                src_root=src_root,
                dst_root=dst_root,
                relocated_map=relocated_map,
                context_comp_id=cur_comp_id,
                external_relocated=external_relocated,
                unresolved=unresolved,
                source_records=source_records,
            )
        return out
    if isinstance(obj, list):
        return [
            _rewrite_json_paths(
                item,
                src_root=src_root,
                dst_root=dst_root,
                relocated_map=relocated_map,
                context_comp_id=context_comp_id,
                external_relocated=external_relocated,
                unresolved=unresolved,
                source_records=source_records,
            )
            for item in obj
        ]
    if isinstance(obj, str) and _is_path_like_string(obj):
        p = Path(obj)
        if not p.is_absolute():
            # Already relative — ensure it resolves cleanly inside dst_root
            cand = (dst_root / p).resolve()
            if cand.exists():
                return obj
            return obj

        norm_key = str(p.resolve()).lower() if p.exists() else obj.lower()
        if norm_key in relocated_map:
            return relocated_map[norm_key]

        # Case 1: absolute path pointing INSIDE src_root -> translate directly to dst_root relative
        try:
            rel_inside_src = p.resolve().relative_to(src_root.resolve())
            dst_cand = (dst_root / rel_inside_src).resolve()
            if dst_cand.exists():
                rel_str = str(rel_inside_src)
                relocated_map[norm_key] = rel_str
                return rel_str
        except ValueError:
            pass

        # Case 2: absolute path pointing OUTSIDE src_root (e.g., work_meshes/*) -> copy into dst_root!
        if p.exists() and p.is_file():
            fname = sanitize_filename(p.stem) + p.suffix.lower()
            low_name = fname.lower()
            if any(tag in low_name for tag in ("seam_diag", "bridge_only", "preview")):
                dst_file = dst_root / "assemblies" / "diagnostics" / fname
            elif context_comp_id:
                dst_file = dst_root / "components" / sanitize_filename(context_comp_id) / "raw" / fname
            else:
                dst_file = dst_root / "assemblies" / "external_preserved" / fname
            # Handle duplicate differing file names safely
            if dst_file.exists() and compute_sha256(dst_file) != compute_sha256(p):
                idx = 2
                while True:
                    cand = dst_file.with_name(f"{dst_file.stem}_v{idx:02d}{dst_file.suffix}")
                    if not cand.exists() or compute_sha256(cand) == compute_sha256(p):
                        dst_file = cand
                        break
                    idx += 1
            _copy_if_missing_or_different(p, dst_file)
            rel_str = _normalize_sep(dst_file, dst_root)
            relocated_map[norm_key] = rel_str
            source_records[rel_str] = str(p.resolve())
            external_relocated.append(f"{p.name} -> {rel_str}")
            return rel_str

        unresolved.append(obj)
        return obj
    return obj


def _rewrite_sqlite_paths(
    db_path: Path,
    *,
    src_root: Path,
    dst_root: Path,
    relocated_map: dict[str, str],
) -> None:
    """Rewrite absolute source-root or relocated external paths inside SQLite tables."""
    if not db_path.exists():
        return
    src_prefix = str(src_root.resolve()).rstrip("\\/")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        table_cols: dict[str, list[str]] = {
            "assemblies": ["merged_cache_path", "graph_json_path"],
            "components": ["raw_mesh_path", "active_mesh_path", "metadata_json"],
            "component_history": ["checkpoint_path", "metrics_json"],
            "generations": ["raw_mesh_path", "working_mesh_path", "metadata_json_path", "params_json", "validation_json"],
            "checkpoints": ["blend_path", "preview_glb_path"],
            "inspections": ["mesh_path", "report_json_path"],
            "refinement_timeline": ["mesh_path", "blend_path", "evidence_image_path"],
            "refinement_runs": ["original_mesh_path", "final_mesh_path"],
            "refinement_steps": ["pre_checkpoint_path", "post_checkpoint_path"],
        }
        for tbl, cols in table_cols.items():
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
            ).fetchone()
            if not exists:
                continue
            existing_cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            use_cols = [c for c in cols if c in existing_cols]
            if not use_cols:
                continue
            rows = conn.execute(f"SELECT id, {', '.join(use_cols)} FROM {tbl}").fetchall()
            for r in rows:
                updates: dict[str, str] = {}
                for c in use_cols:
                    val = r[c]
                    if not isinstance(val, str) or not val:
                        continue
                    new_val = val
                    # First replace any explicitly relocated external paths (case-insensitive)
                    for ext_key, rel_str in relocated_map.items():
                        for variant in (ext_key, ext_key.replace("\\", "/"), ext_key.replace("\\", "\\\\")):
                            if variant in new_val.lower():
                                # Preserve exact relative string replacement
                                idx = new_val.lower().find(variant)
                                while idx >= 0:
                                    repl = rel_str.replace("\\", "\\\\") if "\\\\" in variant else rel_str
                                    new_val = new_val[:idx] + repl + new_val[idx + len(variant):]
                                    idx = new_val.lower().find(variant, idx + len(repl))
                    # Replace src_root prefix references
                    for sp in (src_prefix, src_prefix.replace("\\", "/"), src_prefix.replace("\\", "\\\\")):
                        if sp.lower() in new_val.lower():
                            idx = new_val.lower().find(sp.lower())
                            while idx >= 0:
                                tail_sep = new_val[idx + len(sp): idx + len(sp) + 2]
                                cut = len(sp)
                                if tail_sep.startswith("\\\\"):
                                    cut += 2
                                elif tail_sep.startswith(("\\", "/")):
                                    cut += 1
                                new_val = new_val[:idx] + new_val[idx + cut:]
                                idx = new_val.lower().find(sp.lower(), idx)
                    if new_val != val:
                        updates[c] = new_val
                if updates:
                    set_sql = ", ".join(f"{k}=?" for k in updates)
                    conn.execute(
                        f"UPDATE {tbl} SET {set_sql} WHERE id=?",
                        (*updates.values(), r["id"]),
                    )
        conn.commit()
    finally:
        conn.close()


def _scan_temp_markers(dst_root: Path, src_root: Path) -> list[str]:
    src_prefix = str(src_root.resolve()).lower().rstrip("\\/")
    markers = list(_TEMP_MARKERS) + [src_prefix, src_prefix.replace("\\", "/")]
    hits: list[str] = []
    for jf in [dst_root / "project.json", *sorted((dst_root / "assemblies").glob("*.json"))]:
        if not jf.exists():
            continue
        txt = jf.read_text(encoding="utf-8", errors="ignore").lower()
        for m in markers:
            if m in txt:
                hits.append(f"{jf.relative_to(dst_root)}: matched '{m}'")
    db_path = dst_root / "project.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            for (tbl,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                for row in conn.execute(f"SELECT * FROM {tbl}").fetchall():
                    for ci, val in enumerate(row):
                        if isinstance(val, str):
                            low = val.lower()
                            for m in markers:
                                if m in low:
                                    hits.append(f"project.db:{tbl}.{cols[ci]}: matched '{m}'")
                                    break
        finally:
            conn.close()
    return hits


def promote_project_to_permanent(
    *,
    source_project_dir: Path,
    dest_parent_dir: Path,
    project_name: str,
    asset_category: AssetCategory | None = None,
    description: str = "",
    extra_global_refs: dict[str, Path] | None = None,
    extra_component_refs: dict[str, dict[str, Path]] | None = None,
    extra_assembly_files: list[Path] | None = None,
    master_rel_override: str | None = None,
    overwrite: bool = False,
) -> ProjectArchivalReport:
    """Copy a Forge3D project into permanent storage, self-contained & SHA-256 verified."""
    src_root = Path(source_project_dir).resolve()
    if not src_root.exists() or not (src_root / "project.json").exists():
        raise FileNotFoundError(f"Source project missing or invalid: {src_root}")

    safe_name = sanitize_filename(project_name)
    dst_root = (Path(dest_parent_dir).resolve() / safe_name)
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"Destination project already exists (refusing overwrite): {dst_root}")
        shutil.rmtree(dst_root)

    dst_root.mkdir(parents=True, exist_ok=True)
    source_records: dict[str, str] = {}

    # 1. Copy all non-transient project files (NEVER move or delete source!)
    for item in sorted(src_root.rglob("*")):
        rel = item.relative_to(src_root)
        if rel.parts and rel.parts[0].lower() in _SKIP_TOP_DIRS:
            continue
        if item.suffix.lower() in (".tmp", ".lock"):
            continue
        if item.name.endswith(("-wal", "-shm")):
            continue
        target = dst_root / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            source_records[str(rel)] = str(item.resolve())

    # Ensure canonical project structure exists
    ProjectManager.ensure_structure(dst_root)

    # Checkpoint SQLite WAL cleanly on copied DB (if source had WAL)
    wal_src = src_root / "project.db-wal"
    if wal_src.exists():
        shutil.copy2(wal_src, dst_root / "project.db-wal")
        shm_src = src_root / "project.db-shm"
        if shm_src.exists():
            shutil.copy2(shm_src, dst_root / "project.db-shm")
        conn = sqlite3.connect(str(dst_root / "project.db"))
        try:
            conn.execute("PRAGMA wal_checkpoint(FULL);")
        finally:
            conn.close()
        for suf in ("-wal", "-shm"):
            wf = dst_root / f"project.db{suf}"
            if wf.exists():
                try:
                    wf.unlink()
                except OSError:
                    pass

    # 2. Copy any extra assembly GLBs (e.g. Treasure Chest modular GLB & swap snapshots)
    if extra_assembly_files:
        for ef in extra_assembly_files:
            ep = Path(ef).resolve()
            if not ep.exists():
                raise FileNotFoundError(f"Extra assembly file not found: {ep}")
            dst_ef = dst_root / "assemblies" / sanitize_filename(ep.stem)
            dst_ef = dst_ef.with_suffix(ep.suffix.lower())
            _copy_if_missing_or_different(ep, dst_ef)
            source_records[_normalize_sep(dst_ef, dst_root)] = str(ep)

    # 3. Rewrite absolute / external paths inside all assemblies/*.json
    relocated_map: dict[str, str] = {}
    external_relocated: list[str] = []
    unresolved_refs: list[str] = []

    for asm_json in sorted((dst_root / "assemblies").glob("*.json")):
        raw = json.loads(asm_json.read_text(encoding="utf-8"))
        rewritten = _rewrite_json_paths(
            raw,
            src_root=src_root,
            dst_root=dst_root,
            relocated_map=relocated_map,
            context_comp_id=None,
            external_relocated=external_relocated,
            unresolved=unresolved_refs,
            source_records=source_records,
        )
        atomic_write_text(asm_json, json.dumps(rewritten, indent=2), keep_backup=False)

    # 4. Rewrite paths in SQLite DB
    _rewrite_sqlite_paths(
        dst_root / "project.db",
        src_root=src_root,
        dst_root=dst_root,
        relocated_map=relocated_map,
    )

    # 5. Open promoted project via ProjectManager & attach global + dedicated component refs
    pm = ProjectManager.open(dst_root)
    global_refs_copied: list[str] = []
    component_refs_copied: list[str] = []
    try:
        pm.metadata.name = project_name
        if asset_category is not None:
            pm.metadata.asset_category = asset_category
        if description:
            pm.metadata.description = description

        # Attach global references (copy into references/originals/)
        if extra_global_refs:
            existing_slots = {r.slot.value for r in pm.metadata.references}
            for slot_key, src_img in extra_global_refs.items():
                sp = Path(src_img).resolve()
                if not sp.exists():
                    raise FileNotFoundError(f"Global ref missing for slot '{slot_key}': {sp}")
                slot_enum = ReferenceSlotType(slot_key.lower())
                dst_img = pm.references_originals_dir / sanitize_filename(sp.stem)
                dst_img = dst_img.with_suffix(sp.suffix.lower())
                _copy_if_missing_or_different(sp, dst_img)
                dst_proc = pm.references_processed_dir / dst_img.name
                _copy_if_missing_or_different(sp, dst_proc)
                rel_orig = _normalize_sep(dst_img, dst_root)
                rel_proc = _normalize_sep(dst_proc, dst_root)
                source_records[rel_orig] = str(sp)
                source_records[rel_proc] = str(sp)
                w, h, has_a = _image_info(dst_img)
                if slot_enum.value not in existing_slots:
                    pm.metadata.references.append(
                        ReferenceImageItem(
                            slot=slot_enum,
                            original_rel_path=rel_orig,
                            processed_rel_path=rel_proc,
                            source_filename=sp.name,
                            width=w,
                            height=h,
                            has_alpha=has_a,
                            annotation="Archived original reference (Phase 5A.1 permanent preservation)",
                        )
                    )
                    existing_slots.add(slot_enum.value)
                global_refs_copied.append(f"{slot_key}: {sp.name} -> {rel_orig}")

        # Open assembly graph & attach dedicated component refs + optional master override
        cwm = ComponentWorkspaceManager(pm)
        graph = cwm.init_or_load_assembly()
        if master_rel_override:
            mp = resolve_project_path(pm, master_rel_override)
            if not mp.exists():
                raise FileNotFoundError(f"master_rel_override not found inside destination: {mp}")
            graph.assembled_master_rel_path = master_rel_override
            graph.assembled_master_sha256 = compute_sha256(mp)
        elif graph.assembled_master_rel_path:
            mp = resolve_project_path(pm, graph.assembled_master_rel_path)
            if mp.exists():
                graph.assembled_master_sha256 = compute_sha256(mp)

        # Ensure active_model_rel_path points to the assembled master if present
        if graph.assembled_master_rel_path:
            mp = resolve_project_path(pm, graph.assembled_master_rel_path)
            if mp.exists():
                pm.metadata.active_model_rel_path = graph.assembled_master_rel_path

        if extra_component_refs:
            for comp_key, slot_map in extra_component_refs.items():
                node = graph.nodes.get(comp_key)
                if node is None:
                    node = next(
                        (n for n in graph.nodes.values() if n.role_tag.lower() == comp_key.lower()),
                        None,
                    )
                if node is None:
                    raise KeyError(f"Component '{comp_key}' not found in assembly graph {graph.assembly_id}")
                dirs = cwm.ensure_component_dirs(node.component_id)
                existing_ded = {r.view_slot for r in node.references if r.provenance == ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE}
                for slot_key, src_img in slot_map.items():
                    sp = Path(src_img).resolve()
                    if not sp.exists():
                        raise FileNotFoundError(f"Component ref missing ({comp_key}/{slot_key}): {sp}")
                    dst_img = (dirs["refs_dedicated"] / sanitize_filename(sp.stem)).with_suffix(sp.suffix.lower())
                    _copy_if_missing_or_different(sp, dst_img)
                    rel_c = _normalize_sep(dst_img, dst_root)
                    source_records[rel_c] = str(sp)
                    w, h, _ = _image_info(dst_img)
                    if slot_key not in existing_ded:
                        item = ComponentReferenceItem(
                            view_slot=slot_key,
                            image_rel_path=rel_c,
                            source_filename=sp.name,
                            source_sha256=compute_sha256(dst_img),
                            provenance=ReferenceProvenance.INDEPENDENT_DETAIL_REFERENCE,
                            native_width=w,
                            native_height=h,
                            notes="Archived dedicated high-res component reference",
                        )
                        node.references.append(item)
                        node.regional_ref_ids.append(item.ref_id)
                        existing_ded.add(slot_key)
                    component_refs_copied.append(f"{node.name}/{slot_key}: {sp.name} -> {rel_c}")

        cwm.save_assembly(graph)
        pm.save()
        master_rel = graph.assembled_master_rel_path or ""
        master_sha = graph.assembled_master_sha256 or ""
    finally:
        pm.close()

    # 6. Check for zero lingering temp markers
    lingering = _scan_temp_markers(dst_root, src_root)

    # 7. Write SHA256_MANIFEST.json for all archived files
    records: list[ArchivedFileRecord] = []
    for fpath in sorted(dst_root.rglob("*")):
        if not fpath.is_file() or fpath.name == "SHA256_MANIFEST.json" or fpath.suffix.lower() == ".bak":
            continue
        rel_str = str(fpath.relative_to(dst_root))
        low = rel_str.lower()
        if "assembled_master" in low or low.endswith("treasure_chest_modular.glb"):
            role = "assembled_master"
        elif low.startswith("meshes\\generated_raw") or low.startswith("meshes/generated_raw"):
            role = "raw_generated"
        elif "refs\\dedicated" in low or "refs/dedicated" in low:
            role = "dedicated_component_ref"
        elif "references\\originals" in low or "references/originals" in low:
            role = "global_reference"
        elif low.startswith("components"):
            role = "component_asset"
        elif low.startswith("assemblies"):
            role = "assembly_asset"
        else:
            role = "project_metadata"
        records.append(
            ArchivedFileRecord(
                rel_path=rel_str,
                sha256=compute_sha256(fpath),
                size_bytes=int(fpath.stat().st_size),
                role=role,
                source_path=source_records.get(rel_str, ""),
            )
        )

    manifest_path = dst_root / "SHA256_MANIFEST.json"
    manifest_payload = {
        "schema_version": 1,
        "project_name": project_name,
        "archived_at": utc_now_iso(),
        "source_project_dir": str(src_root),
        "master_rel_path": master_rel,
        "master_sha256": master_sha,
        "file_count": len(records),
        "files": [r.model_dump(mode="json") for r in records],
    }
    atomic_write_text(manifest_path, json.dumps(manifest_payload, indent=2), keep_backup=False)

    # 8. Reopen verification through ProjectManager & ComponentWorkspaceManager
    reopen_ok = False
    all_resolved = True
    pm2 = ProjectManager.open(dst_root)
    try:
        cwm2 = ComponentWorkspaceManager(pm2)
        g2 = cwm2.init_or_load_assembly()
        if g2.assembled_master_rel_path:
            mp2 = resolve_project_path(pm2, g2.assembled_master_rel_path)
            if not mp2.exists() or dst_root.resolve() not in mp2.resolve().parents:
                all_resolved = False
                unresolved_refs.append(g2.assembled_master_rel_path)
        for node in g2.nodes.values():
            for attr in ("raw_mesh_rel_path", "active_mesh_rel_path", "prepared_mesh_rel_path"):
                rp = getattr(node, attr)
                if rp:
                    resolved = resolve_project_path(pm2, rp)
                    if not resolved.exists() or dst_root.resolve() not in resolved.resolve().parents:
                        all_resolved = False
                        unresolved_refs.append(f"{node.name}.{attr}: {rp}")
            for cand in node.candidates:
                for attr in ("raw_mesh_rel_path", "working_mesh_rel_path"):
                    rp = getattr(cand, attr)
                    if rp:
                        resolved = resolve_project_path(pm2, rp)
                        if not resolved.exists() or dst_root.resolve() not in resolved.resolve().parents:
                            all_resolved = False
                            unresolved_refs.append(f"{cand.label}.{attr}: {rp}")
            for cref in node.references:
                resolved = resolve_project_path(pm2, cref.image_rel_path)
                if not resolved.exists() or dst_root.resolve() not in resolved.resolve().parents:
                    all_resolved = False
                    unresolved_refs.append(f"{node.name}.ref[{cref.view_slot}]: {cref.image_rel_path}")
        for gref in pm2.metadata.references:
            resolved = resolve_project_path(pm2, gref.original_rel_path)
            if not resolved.exists() or dst_root.resolve() not in resolved.resolve().parents:
                all_resolved = False
                unresolved_refs.append(f"global_ref[{gref.slot.value}]: {gref.original_rel_path}")
        reopen_ok = True
    finally:
        pm2.close()

    return ProjectArchivalReport(
        project_name=project_name,
        source_project_dir=str(src_root),
        dest_project_dir=str(dst_root),
        master_rel_path=master_rel,
        master_sha256=master_sha,
        file_count=len(records),
        external_files_relocated=external_relocated,
        global_refs_copied=global_refs_copied,
        component_refs_copied=component_refs_copied,
        unresolved_external_refs=unresolved_refs,
        lingering_temp_markers=lingering,
        reopen_verified=reopen_ok,
        all_assets_resolved=all_resolved,
        manifest_path=str(manifest_path),
    )
