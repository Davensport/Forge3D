"""Per-project SQLite database (WAL mode) for jobs, operations, checkpoints, and exports."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from forge3d.core.models import (
    CheckpointRecord,
    ExportRecord,
    GenerationRecord,
    JobRecord,
    OperationRecord,
    utc_now_iso,
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    total_steps INTEGER NOT NULL DEFAULT 0,
    completed_steps INTEGER NOT NULL DEFAULT 0,
    current_step TEXT NOT NULL DEFAULT '',
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
    eta_seconds REAL,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    summary TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    step_name TEXT NOT NULL DEFAULT '',
    blend_path TEXT NOT NULL,
    preview_glb_path TEXT NOT NULL DEFAULT '',
    vertex_count INTEGER NOT NULL DEFAULT 0,
    face_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    id TEXT PRIMARY KEY,
    export_format TEXT NOT NULL,
    output_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    vertex_count INTEGER NOT NULL DEFAULT 0,
    face_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generations (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL DEFAULT '',
    backend_id TEXT NOT NULL DEFAULT 'hy3dgen_local',
    model_id TEXT NOT NULL DEFAULT '',
    model_version TEXT NOT NULL DEFAULT '',
    seed INTEGER NOT NULL DEFAULT 42,
    candidate_index INTEGER NOT NULL DEFAULT 0,
    views_used_json TEXT NOT NULL DEFAULT '[]',
    params_json TEXT NOT NULL DEFAULT '{}',
    raw_mesh_path TEXT NOT NULL DEFAULT '',
    working_mesh_path TEXT NOT NULL DEFAULT '',
    metadata_json_path TEXT NOT NULL DEFAULT '',
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    inference_seconds REAL NOT NULL DEFAULT 0.0,
    mesh_extraction_seconds REAL NOT NULL DEFAULT 0.0,
    load_seconds REAL NOT NULL DEFAULT 0.0,
    peak_vram_mb REAL NOT NULL DEFAULT 0.0,
    vertex_count INTEGER NOT NULL DEFAULT 0,
    triangle_count INTEGER NOT NULL DEFAULT 0,
    validation_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    mesh_path TEXT NOT NULL,
    mesh_hash TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'prop',
    mode TEXT NOT NULL DEFAULT 'full',
    report_json_path TEXT NOT NULL,
    finding_count INTEGER NOT NULL DEFAULT 0,
    critical_count INTEGER NOT NULL DEFAULT 0,
    vision_status TEXT NOT NULL DEFAULT 'not_run',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ops_created ON operations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chk_created ON checkpoints(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_gen_created ON generations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_insp_created ON inspections(created_at DESC);
"""


class ProjectDatabase:
    """Thread-safe SQLite repository scoped to a single Forge3D project."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_SCHEMA_SQL)
            existing_cols = {
                r["name"] for r in self._conn.execute("PRAGMA table_info(generations)").fetchall()
            }
            for col_name, col_def in (
                ("inference_seconds", "REAL NOT NULL DEFAULT 0.0"),
                ("mesh_extraction_seconds", "REAL NOT NULL DEFAULT 0.0"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE generations ADD COLUMN {col_name} {col_def}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Jobs ---
    def upsert_job(self, job: JobRecord) -> None:
        job.updated_at = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, title, status, total_steps, completed_steps, current_step,
                    elapsed_seconds, eta_seconds, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    status=excluded.status,
                    total_steps=excluded.total_steps,
                    completed_steps=excluded.completed_steps,
                    current_step=excluded.current_step,
                    elapsed_seconds=excluded.elapsed_seconds,
                    eta_seconds=excluded.eta_seconds,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    job.id,
                    job.title,
                    job.status,
                    job.total_steps,
                    job.completed_steps,
                    job.current_step,
                    job.elapsed_seconds,
                    job.eta_seconds,
                    job.error_message,
                    job.created_at,
                    job.updated_at,
                ),
            )
            self._conn.commit()

    def list_jobs(self, limit: int = 100) -> list[JobRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [JobRecord(**dict(r)) for r in rows]

    # --- Operations ---
    def add_operation(self, op: OperationRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO operations (
                    id, job_id, tool_name, status, duration_ms, summary, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    op.id,
                    op.job_id,
                    op.tool_name,
                    op.status,
                    op.duration_ms,
                    op.summary,
                    op.details_json,
                    op.created_at,
                ),
            )
            self._conn.commit()

    def list_operations(self, limit: int = 200) -> list[OperationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM operations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [OperationRecord(**dict(r)) for r in rows]

    # --- Checkpoints ---
    def add_checkpoint(self, chk: CheckpointRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO checkpoints (
                    id, label, step_name, blend_path, preview_glb_path,
                    vertex_count, face_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chk.id,
                    chk.label,
                    chk.step_name,
                    chk.blend_path,
                    chk.preview_glb_path,
                    chk.vertex_count,
                    chk.face_count,
                    chk.created_at,
                ),
            )
            self._conn.commit()

    def list_checkpoints(self, limit: int = 100) -> list[CheckpointRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM checkpoints ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [CheckpointRecord(**dict(r)) for r in rows]

    def delete_checkpoint(self, checkpoint_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM checkpoints WHERE id = ?", (checkpoint_id,))
            self._conn.commit()

    # --- Exports ---
    def add_export(self, exp: ExportRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO exports (
                    id, export_format, output_path, file_size_bytes,
                    vertex_count, face_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp.id,
                    exp.export_format,
                    exp.output_path,
                    exp.file_size_bytes,
                    exp.vertex_count,
                    exp.face_count,
                    exp.created_at,
                ),
            )
            self._conn.commit()

    def list_exports(self, limit: int = 100) -> list[ExportRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM exports ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [ExportRecord(**dict(r)) for r in rows]

    # --- AI Generations ---
    def add_generation(self, gen: GenerationRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO generations (
                    id, job_id, backend_id, model_id, model_version, seed, candidate_index,
                    views_used_json, params_json, raw_mesh_path, working_mesh_path,
                    metadata_json_path, duration_seconds, inference_seconds, mesh_extraction_seconds,
                    load_seconds, peak_vram_mb, vertex_count, triangle_count, validation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    working_mesh_path=excluded.working_mesh_path,
                    validation_json=excluded.validation_json
                """,
                (
                    gen.id,
                    gen.job_id,
                    gen.backend_id,
                    gen.model_id,
                    gen.model_version,
                    gen.seed,
                    gen.candidate_index,
                    gen.views_used_json,
                    gen.params_json,
                    gen.raw_mesh_path,
                    gen.working_mesh_path,
                    gen.metadata_json_path,
                    gen.duration_seconds,
                    gen.inference_seconds,
                    gen.mesh_extraction_seconds,
                    gen.load_seconds,
                    gen.peak_vram_mb,
                    gen.vertex_count,
                    gen.triangle_count,
                    gen.validation_json,
                    gen.created_at,
                ),
            )
            self._conn.commit()

    def list_generations(self, limit: int = 100) -> list[GenerationRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM generations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [GenerationRecord(**dict(r)) for r in rows]

    # --- Phase 3 Inspection Reports ---
    def upsert_inspection(
        self,
        *,
        report_id: str,
        mesh_path: str,
        mesh_hash: str,
        category: str,
        mode: str,
        report_json_path: str,
        finding_count: int,
        critical_count: int,
        vision_status: str,
        created_at: str,
        updated_at: str | None = None,
    ) -> None:
        upd = updated_at or utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO inspections (
                    id, mesh_path, mesh_hash, category, mode, report_json_path,
                    finding_count, critical_count, vision_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    finding_count=excluded.finding_count,
                    critical_count=excluded.critical_count,
                    vision_status=excluded.vision_status,
                    updated_at=excluded.updated_at
                """,
                (
                    report_id,
                    mesh_path,
                    mesh_hash,
                    category,
                    mode,
                    report_json_path,
                    finding_count,
                    critical_count,
                    vision_status,
                    created_at,
                    upd,
                ),
            )
            self._conn.commit()

    def list_inspections(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM inspections ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
