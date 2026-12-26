"""Crash recovery scanning & restoration for interrupted jobs and unregistered raw candidates."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge3d.core.models import (
    GenerationRecord,
    JobRecord,
    OperationRecord,
    new_id,
)
from forge3d.generation.validator import validate_generated_mesh
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


@dataclass
class ProjectRecoveryReport:
    interrupted_jobs: list[JobRecord] = field(default_factory=list)
    unregistered_raw_meshes: list[Path] = field(default_factory=list)
    active_model_missing: bool = False
    suggested_active_rel_path: str = ""

    @property
    def has_recoverable_items(self) -> bool:
        return bool(self.interrupted_jobs or self.unregistered_raw_meshes or self.active_model_missing)

    def summary_text(self) -> str:
        parts: list[str] = []
        if self.interrupted_jobs:
            parts.append(f"{len(self.interrupted_jobs)} interrupted job(s)")
        if self.unregistered_raw_meshes:
            parts.append(f"{len(self.unregistered_raw_meshes)} unregistered candidate mesh(es)")
        if self.active_model_missing and self.suggested_active_rel_path:
            parts.append(f"active model pointer repair ({Path(self.suggested_active_rel_path).name})")
        return ", ".join(parts) if parts else "No recovery items found."


def _checkpoint_wal_safely(project: ProjectManager) -> None:
    try:
        with project.db._lock:
            project.db._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            project.db._conn.commit()
    except Exception as exc:
        logger.debug("WAL checkpoint skipped: %s", exc)


def scan_project_for_recovery(project: ProjectManager) -> ProjectRecoveryReport:
    """Inspect SQLite jobs/generations and meshes/generated_raw/ without mutating user files."""
    _checkpoint_wal_safely(project)
    report = ProjectRecoveryReport()

    for job in project.db.list_jobs(limit=200):
        if job.status in ("running", "queued", "paused"):
            report.interrupted_jobs.append(job)

    existing_gens = project.db.list_generations(limit=500)
    known_paths = {str(Path(g.raw_mesh_path).resolve()).lower() for g in existing_gens if g.raw_mesh_path}

    raw_dir = project.generated_raw_meshes_dir
    all_raw_glbs: list[Path] = []
    if raw_dir.exists():
        all_raw_glbs = sorted(raw_dir.glob("*.glb"), key=lambda p: p.stat().st_mtime)
        for glb in all_raw_glbs:
            if str(glb.resolve()).lower() not in known_paths and glb.stat().st_size > 0:
                report.unregistered_raw_meshes.append(glb)

    active_rel = project.metadata.active_model_rel_path
    active_ok = bool(active_rel and (project.root_dir / active_rel).exists())
    if not active_ok and all_raw_glbs:
        report.active_model_missing = True
        report.suggested_active_rel_path = str(all_raw_glbs[-1].relative_to(project.root_dir))

    return report


def apply_project_recovery(project: ProjectManager, report: ProjectRecoveryReport | None = None) -> dict[str, Any]:
    """Commit recovery updates to SQLite & project.json while preserving all existing raw files."""
    rep = report or scan_project_for_recovery(project)
    recovered_candidates: list[str] = []
    updated_jobs: list[str] = []

    for glb in rep.unregistered_raw_meshes:
        meta_path = glb.with_suffix(".meta.json")
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not parse sidecar %s: %s", meta_path, exc)

        val_report = validate_generated_mesh(glb)
        if not val_report.valid:
            logger.warning("Skipping corrupt candidate during recovery: %s (%s)", glb, val_report.issues)
            continue

        rec = GenerationRecord(
            id=str(meta.get("generation_id") or new_id("gen")),
            job_id=str(meta.get("job_id") or ""),
            backend_id=str(meta.get("backend_id") or "hy3dgen_local"),
            model_id=str(meta.get("model_id") or "hunyuan3d-2mv"),
            model_version=str(meta.get("model_version") or "recovered"),
            seed=int(meta.get("seed", 42)),
            candidate_index=int(meta.get("candidate_index", 0)),
            views_used_json=json.dumps(meta.get("views_used") or []),
            params_json=json.dumps(meta.get("params") or {}),
            raw_mesh_path=str(glb.resolve()),
            metadata_json_path=str(meta_path.resolve()) if meta_path.exists() else "",
            duration_seconds=float(meta.get("duration_seconds", 0.0)),
            inference_seconds=float(meta.get("inference_seconds", 0.0)),
            mesh_extraction_seconds=float(meta.get("mesh_extraction_seconds", 0.0)),
            load_seconds=float(meta.get("load_seconds", 0.0)),
            peak_vram_mb=float(meta.get("peak_vram_mb", 0.0)),
            vertex_count=val_report.vertex_count,
            triangle_count=val_report.triangle_count,
            validation_json=val_report.model_dump_json(),
        )
        project.record_generation(rec)
        recovered_candidates.append(str(glb))

    all_gens = project.db.list_generations(limit=500)
    gen_job_ids = {g.job_id for g in all_gens if g.job_id}
    for job in rep.interrupted_jobs:
        if job.id in gen_job_ids:
            job.status = "recovered"
            job.current_step = "Recovered completed candidate after restart"
        else:
            job.status = "interrupted"
            job.current_step = "Interrupted by application exit/crash"
        project.record_job(job)
        updated_jobs.append(job.id)

    repaired_active = False
    if rep.active_model_missing and rep.suggested_active_rel_path:
        project.metadata.active_model_rel_path = rep.suggested_active_rel_path
        project.save()
        repaired_active = True

    if recovered_candidates or updated_jobs or repaired_active:
        project.record_operation(
            OperationRecord(
                tool_name="project_recovery",
                status="ok",
                summary=(
                    f"Recovered {len(recovered_candidates)} candidate(s), "
                    f"reconciled {len(updated_jobs)} interrupted job(s)"
                    + (", repaired active model path" if repaired_active else "")
                ),
            )
        )
    _checkpoint_wal_safely(project)
    return {
        "recovered_candidates": recovered_candidates,
        "updated_jobs": updated_jobs,
        "repaired_active_model": repaired_active,
    }
