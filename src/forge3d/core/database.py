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

CREATE TABLE IF NOT EXISTS refinement_runs (
    id TEXT PRIMARY KEY,
    project_name TEXT NOT NULL DEFAULT '',
    original_mesh_path TEXT NOT NULL DEFAULT '',
    original_sha256 TEXT NOT NULL DEFAULT '',
    final_mesh_path TEXT NOT NULL DEFAULT '',
    final_sha256 TEXT NOT NULL DEFAULT '',
    approval_mode TEXT NOT NULL DEFAULT 'suggest_only',
    status TEXT NOT NULL DEFAULT 'running',
    total_steps INTEGER NOT NULL DEFAULT 0,
    accepted_steps INTEGER NOT NULL DEFAULT 0,
    rejected_steps INTEGER NOT NULL DEFAULT 0,
    rollback_count INTEGER NOT NULL DEFAULT 0,
    recovery_count INTEGER NOT NULL DEFAULT 0,
    wall_seconds REAL NOT NULL DEFAULT 0.0,
    peak_rss_mb REAL NOT NULL DEFAULT 0.0,
    sandbox_disk_mb REAL NOT NULL DEFAULT 0.0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refinement_steps (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_index INTEGER NOT NULL DEFAULT 0,
    cluster_id TEXT NOT NULL DEFAULT '',
    defect_class TEXT NOT NULL DEFAULT '',
    evidence_tier TEXT NOT NULL DEFAULT '',
    evidence_quality TEXT NOT NULL DEFAULT '',
    localization_class TEXT NOT NULL DEFAULT '',
    operation_name TEXT NOT NULL DEFAULT '',
    risk_tier TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    tx_state TEXT NOT NULL DEFAULT 'prepared',
    verdict TEXT NOT NULL DEFAULT 'pending',
    blocking_reasons_json TEXT NOT NULL DEFAULT '[]',
    rejection_reasons_json TEXT NOT NULL DEFAULT '[]',
    rollback_reason TEXT NOT NULL DEFAULT '',
    attempt_number INTEGER NOT NULL DEFAULT 1,
    pre_checkpoint_path TEXT NOT NULL DEFAULT '',
    post_checkpoint_path TEXT NOT NULL DEFAULT '',
    metrics_before_json TEXT NOT NULL DEFAULT '{}',
    metrics_after_json TEXT NOT NULL DEFAULT '{}',
    protected_eval_json TEXT NOT NULL DEFAULT '{}',
    operation_ms REAL NOT NULL DEFAULT 0.0,
    render_ms REAL NOT NULL DEFAULT 0.0,
    eval_ms REAL NOT NULL DEFAULT 0.0,
    rollback_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refinement_timeline (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT '',
    parent_id TEXT NOT NULL DEFAULT '',
    label TEXT NOT NULL DEFAULT '',
    is_original INTEGER NOT NULL DEFAULT 0,
    mesh_path TEXT NOT NULL DEFAULT '',
    blend_path TEXT NOT NULL DEFAULT '',
    mesh_sha256 TEXT NOT NULL DEFAULT '',
    operation_name TEXT NOT NULL DEFAULT '',
    operation_summary TEXT NOT NULL DEFAULT '',
    target_region TEXT NOT NULL DEFAULT '',
    risk_tier TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT 'unchanged',
    approval_source TEXT NOT NULL DEFAULT '',
    metrics_before_json TEXT NOT NULL DEFAULT '{}',
    metrics_after_json TEXT NOT NULL DEFAULT '{}',
    evidence_image_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refinement_rejections (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT '',
    cluster_id TEXT NOT NULL DEFAULT '',
    defect_class TEXT NOT NULL DEFAULT '',
    operation_name TEXT NOT NULL DEFAULT '',
    risk_tier TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT 'rejected',
    reason TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assemblies (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_category TEXT NOT NULL DEFAULT 'prop',
    root_component_id TEXT NOT NULL DEFAULT '',
    active_variants_json TEXT NOT NULL DEFAULT '{}',
    merged_cache_path TEXT NOT NULL DEFAULT '',
    merged_cache_sha256 TEXT NOT NULL DEFAULT '',
    graph_json_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS components (
    id TEXT PRIMARY KEY,
    assembly_id TEXT NOT NULL,
    name TEXT NOT NULL,
    role_tag TEXT NOT NULL DEFAULT '',
    parent_component_id TEXT NOT NULL DEFAULT '',
    attached_socket_id TEXT NOT NULL DEFAULT '',
    assembly_mode TEXT NOT NULL DEFAULT 'root',
    source_type TEXT NOT NULL DEFAULT 'extracted',
    raw_mesh_path TEXT NOT NULL DEFAULT '',
    raw_sha256 TEXT NOT NULL DEFAULT '',
    active_mesh_path TEXT NOT NULL DEFAULT '',
    active_sha256 TEXT NOT NULL DEFAULT '',
    variant_group TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'draft',
    locked INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS component_sockets (
    id TEXT PRIMARY KEY,
    owner_component_id TEXT NOT NULL,
    name TEXT NOT NULL,
    transform_json TEXT NOT NULL DEFAULT '{}',
    interface_radius REAL NOT NULL DEFAULT 0.0,
    interface_normal_json TEXT NOT NULL DEFAULT '[0.0, 0.0, 1.0]',
    compatibility_tags_json TEXT NOT NULL DEFAULT '[]',
    attachment_mode TEXT NOT NULL DEFAULT 'rigid_socket',
    rig_bone_hint TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS component_history (
    id TEXT PRIMARY KEY,
    component_id TEXT NOT NULL,
    assembly_id TEXT NOT NULL,
    action TEXT NOT NULL,
    before_sha256 TEXT NOT NULL DEFAULT '',
    after_sha256 TEXT NOT NULL DEFAULT '',
    checkpoint_path TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    approval_source TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS texture_sets (
    id TEXT PRIMARY KEY,
    target_id TEXT NOT NULL,
    uv_method TEXT NOT NULL DEFAULT 'existing_uv',
    proxy_mesh_path TEXT NOT NULL DEFAULT '',
    high_poly_sha256 TEXT NOT NULL DEFAULT '',
    resolution INTEGER NOT NULL DEFAULT 2048,
    maps_json TEXT NOT NULL DEFAULT '{}',
    generation_source TEXT NOT NULL DEFAULT 'ref_projection',
    material_zones_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ops_created ON operations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chk_created ON checkpoints(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_gen_created ON generations(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_insp_created ON inspections(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_refrun_created ON refinement_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_refstep_run ON refinement_steps(run_id, step_index ASC);
CREATE INDEX IF NOT EXISTS idx_refstep_created ON refinement_steps(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reftl_created ON refinement_timeline(created_at ASC);
CREATE INDEX IF NOT EXISTS idx_refrej_created ON refinement_rejections(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_comp_assembly ON components(assembly_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_sock_owner ON component_sockets(owner_component_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_comphist_comp ON component_history(component_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_texset_target ON texture_sets(target_id, created_at DESC);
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

    # --- Phase 4A Refinement Runs & Steps ---
    def upsert_refinement_run(self, record: dict) -> None:
        now = utc_now_iso()
        created = str(record.get("created_at") or now)
        updated = str(record.get("updated_at") or now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO refinement_runs (
                    id, project_name, original_mesh_path, original_sha256,
                    final_mesh_path, final_sha256, approval_mode, status,
                    total_steps, accepted_steps, rejected_steps, rollback_count,
                    recovery_count, wall_seconds, peak_rss_mb, sandbox_disk_mb,
                    summary_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    project_name=excluded.project_name,
                    original_mesh_path=excluded.original_mesh_path,
                    original_sha256=excluded.original_sha256,
                    final_mesh_path=excluded.final_mesh_path,
                    final_sha256=excluded.final_sha256,
                    approval_mode=excluded.approval_mode,
                    status=excluded.status,
                    total_steps=excluded.total_steps,
                    accepted_steps=excluded.accepted_steps,
                    rejected_steps=excluded.rejected_steps,
                    rollback_count=excluded.rollback_count,
                    recovery_count=excluded.recovery_count,
                    wall_seconds=excluded.wall_seconds,
                    peak_rss_mb=excluded.peak_rss_mb,
                    sandbox_disk_mb=excluded.sandbox_disk_mb,
                    summary_json=excluded.summary_json,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["id"]),
                    str(record.get("project_name", "")),
                    str(record.get("original_mesh_path", "")),
                    str(record.get("original_sha256", "")),
                    str(record.get("final_mesh_path", "")),
                    str(record.get("final_sha256", "")),
                    str(record.get("approval_mode", "suggest_only")),
                    str(record.get("status", "running")),
                    int(record.get("total_steps", 0)),
                    int(record.get("accepted_steps", 0)),
                    int(record.get("rejected_steps", 0)),
                    int(record.get("rollback_count", 0)),
                    int(record.get("recovery_count", 0)),
                    float(record.get("wall_seconds", 0.0)),
                    float(record.get("peak_rss_mb", 0.0)),
                    float(record.get("sandbox_disk_mb", 0.0)),
                    str(record.get("summary_json", "{}")),
                    created,
                    updated,
                ),
            )
            self._conn.commit()

    def get_refinement_run(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM refinement_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_refinement_runs(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM refinement_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_refinement_step(self, record: dict) -> None:
        now = utc_now_iso()
        created = str(record.get("created_at") or now)
        updated = str(record.get("updated_at") or now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO refinement_steps (
                    id, run_id, step_index, cluster_id, defect_class,
                    evidence_tier, evidence_quality, localization_class,
                    operation_name, risk_tier, params_json, tx_state, verdict,
                    blocking_reasons_json, rejection_reasons_json, rollback_reason,
                    attempt_number, pre_checkpoint_path, post_checkpoint_path,
                    metrics_before_json, metrics_after_json, protected_eval_json,
                    operation_ms, render_ms, eval_ms, rollback_ms, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    tx_state=excluded.tx_state,
                    verdict=excluded.verdict,
                    blocking_reasons_json=excluded.blocking_reasons_json,
                    rejection_reasons_json=excluded.rejection_reasons_json,
                    rollback_reason=excluded.rollback_reason,
                    attempt_number=excluded.attempt_number,
                    pre_checkpoint_path=excluded.pre_checkpoint_path,
                    post_checkpoint_path=excluded.post_checkpoint_path,
                    metrics_before_json=excluded.metrics_before_json,
                    metrics_after_json=excluded.metrics_after_json,
                    protected_eval_json=excluded.protected_eval_json,
                    operation_ms=excluded.operation_ms,
                    render_ms=excluded.render_ms,
                    eval_ms=excluded.eval_ms,
                    rollback_ms=excluded.rollback_ms,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["id"]),
                    str(record["run_id"]),
                    int(record.get("step_index", 0)),
                    str(record.get("cluster_id", "")),
                    str(record.get("defect_class", "")),
                    str(record.get("evidence_tier", "")),
                    str(record.get("evidence_quality", "")),
                    str(record.get("localization_class", "")),
                    str(record.get("operation_name", "")),
                    str(record.get("risk_tier", "")),
                    str(record.get("params_json", "{}")),
                    str(record.get("tx_state", "prepared")),
                    str(record.get("verdict", "pending")),
                    str(record.get("blocking_reasons_json", "[]")),
                    str(record.get("rejection_reasons_json", "[]")),
                    str(record.get("rollback_reason", "")),
                    int(record.get("attempt_number", 1)),
                    str(record.get("pre_checkpoint_path", "")),
                    str(record.get("post_checkpoint_path", "")),
                    str(record.get("metrics_before_json", "{}")),
                    str(record.get("metrics_after_json", "{}")),
                    str(record.get("protected_eval_json", "{}")),
                    float(record.get("operation_ms", 0.0)),
                    float(record.get("render_ms", 0.0)),
                    float(record.get("eval_ms", 0.0)),
                    float(record.get("rollback_ms", 0.0)),
                    created,
                    updated,
                ),
            )
            self._conn.commit()

    def list_refinement_steps(self, run_id: str | None = None, limit: int = 500) -> list[dict]:
        with self._lock:
            if run_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_steps WHERE run_id = ? ORDER BY step_index ASC, created_at ASC LIMIT ?",
                    (run_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_steps ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    # --- Phase 4D Interactive Refinement Timeline & Rejection History ---
    def upsert_timeline_entry(self, record: dict) -> None:
        created = str(record.get("created_at") or utc_now_iso())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO refinement_timeline (
                    id, session_id, parent_id, label, is_original, mesh_path, blend_path,
                    mesh_sha256, operation_name, operation_summary, target_region, risk_tier,
                    outcome, approval_source, metrics_before_json, metrics_after_json,
                    evidence_image_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    label=excluded.label,
                    blend_path=excluded.blend_path,
                    outcome=excluded.outcome,
                    evidence_image_path=excluded.evidence_image_path,
                    metrics_after_json=excluded.metrics_after_json
                """,
                (
                    str(record["id"]),
                    str(record.get("session_id", "")),
                    str(record.get("parent_id", "")),
                    str(record.get("label", "")),
                    int(bool(record.get("is_original", False))),
                    str(record.get("mesh_path", "")),
                    str(record.get("blend_path", "")),
                    str(record.get("mesh_sha256", "")),
                    str(record.get("operation_name", "")),
                    str(record.get("operation_summary", "")),
                    str(record.get("target_region", "")),
                    str(record.get("risk_tier", "")),
                    str(record.get("outcome", "unchanged")),
                    str(record.get("approval_source", "")),
                    str(record.get("metrics_before_json", "{}")),
                    str(record.get("metrics_after_json", "{}")),
                    str(record.get("evidence_image_path", "")),
                    created,
                ),
            )
            self._conn.commit()

    def get_timeline_entry(self, entry_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM refinement_timeline WHERE id = ?", (entry_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_timeline_entries(self, session_id: str | None = None, limit: int = 200) -> list[dict]:
        with self._lock:
            if session_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_timeline WHERE session_id = ? ORDER BY created_at ASC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_timeline ORDER BY created_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def add_refinement_rejection(self, record: dict) -> None:
        created = str(record.get("created_at") or utc_now_iso())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO refinement_rejections (
                    id, session_id, cluster_id, defect_class, operation_name,
                    risk_tier, outcome, reason, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["id"]),
                    str(record.get("session_id", "")),
                    str(record.get("cluster_id", "")),
                    str(record.get("defect_class", "")),
                    str(record.get("operation_name", "")),
                    str(record.get("risk_tier", "")),
                    str(record.get("outcome", "rejected")),
                    str(record.get("reason", "")),
                    str(record.get("metrics_json", "{}")),
                    created,
                ),
            )
            self._conn.commit()

    def list_refinement_rejections(self, session_id: str | None = None, limit: int = 200) -> list[dict]:
        with self._lock:
            if session_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_rejections WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM refinement_rejections ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # --- Phase 4.5A Universal Components, Sockets, Assemblies, History & Future Texture Sets ---
    def upsert_assembly(self, record: dict) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO assemblies (
                    id, name, asset_category, root_component_id, active_variants_json,
                    merged_cache_path, merged_cache_sha256, graph_json_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    asset_category=excluded.asset_category,
                    root_component_id=excluded.root_component_id,
                    active_variants_json=excluded.active_variants_json,
                    merged_cache_path=excluded.merged_cache_path,
                    merged_cache_sha256=excluded.merged_cache_sha256,
                    graph_json_path=excluded.graph_json_path,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["id"]),
                    str(record.get("name", "")),
                    str(record.get("asset_category", "prop")),
                    str(record.get("root_component_id", "")),
                    str(record.get("active_variants_json", "{}")),
                    str(record.get("merged_cache_path", "")),
                    str(record.get("merged_cache_sha256", "")),
                    str(record.get("graph_json_path", "")),
                    str(record.get("created_at") or now),
                    str(record.get("updated_at") or now),
                ),
            )
            self._conn.commit()

    def get_assembly(self, assembly_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM assemblies WHERE id = ?", (assembly_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_assemblies(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM assemblies ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_component(self, record: dict) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO components (
                    id, assembly_id, name, role_tag, parent_component_id, attached_socket_id,
                    assembly_mode, source_type, raw_mesh_path, raw_sha256, active_mesh_path,
                    active_sha256, variant_group, status, locked, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    assembly_id=excluded.assembly_id,
                    name=excluded.name,
                    role_tag=excluded.role_tag,
                    parent_component_id=excluded.parent_component_id,
                    attached_socket_id=excluded.attached_socket_id,
                    assembly_mode=excluded.assembly_mode,
                    source_type=excluded.source_type,
                    raw_mesh_path=excluded.raw_mesh_path,
                    raw_sha256=excluded.raw_sha256,
                    active_mesh_path=excluded.active_mesh_path,
                    active_sha256=excluded.active_sha256,
                    variant_group=excluded.variant_group,
                    status=excluded.status,
                    locked=excluded.locked,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["id"]),
                    str(record.get("assembly_id", "")),
                    str(record.get("name", "")),
                    str(record.get("role_tag", "")),
                    str(record.get("parent_component_id", "")),
                    str(record.get("attached_socket_id", "")),
                    str(record.get("assembly_mode", "root")),
                    str(record.get("source_type", "extracted")),
                    str(record.get("raw_mesh_path", "")),
                    str(record.get("raw_sha256", "")),
                    str(record.get("active_mesh_path", "")),
                    str(record.get("active_sha256", "")),
                    str(record.get("variant_group", "")),
                    str(record.get("status", "draft")),
                    int(bool(record.get("locked", False))),
                    str(record.get("metadata_json", "{}")),
                    str(record.get("created_at") or now),
                    str(record.get("updated_at") or now),
                ),
            )
            self._conn.commit()

    def get_component(self, component_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM components WHERE id = ?", (component_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_components(self, assembly_id: str | None = None, limit: int = 200) -> list[dict]:
        with self._lock:
            if assembly_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM components WHERE assembly_id = ? ORDER BY created_at ASC LIMIT ?",
                    (assembly_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM components ORDER BY created_at ASC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def upsert_component_socket(self, record: dict) -> None:
        created = str(record.get("created_at") or utc_now_iso())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO component_sockets (
                    id, owner_component_id, name, transform_json, interface_radius,
                    interface_normal_json, compatibility_tags_json, attachment_mode,
                    rig_bone_hint, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    owner_component_id=excluded.owner_component_id,
                    name=excluded.name,
                    transform_json=excluded.transform_json,
                    interface_radius=excluded.interface_radius,
                    interface_normal_json=excluded.interface_normal_json,
                    compatibility_tags_json=excluded.compatibility_tags_json,
                    attachment_mode=excluded.attachment_mode,
                    rig_bone_hint=excluded.rig_bone_hint
                """,
                (
                    str(record["id"]),
                    str(record.get("owner_component_id", "")),
                    str(record.get("name", "")),
                    str(record.get("transform_json", "{}")),
                    float(record.get("interface_radius", 0.0)),
                    str(record.get("interface_normal_json", "[0.0, 0.0, 1.0]")),
                    str(record.get("compatibility_tags_json", "[]")),
                    str(record.get("attachment_mode", "rigid_socket")),
                    str(record.get("rig_bone_hint", "")),
                    created,
                ),
            )
            self._conn.commit()

    def list_component_sockets(self, owner_component_id: str | None = None, limit: int = 200) -> list[dict]:
        with self._lock:
            if owner_component_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM component_sockets WHERE owner_component_id = ? ORDER BY created_at ASC LIMIT ?",
                    (owner_component_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM component_sockets ORDER BY created_at ASC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def add_component_history(self, record: dict) -> None:
        created = str(record.get("created_at") or utc_now_iso())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO component_history (
                    id, component_id, assembly_id, action, before_sha256, after_sha256,
                    checkpoint_path, metrics_json, approval_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record["id"]),
                    str(record.get("component_id", "")),
                    str(record.get("assembly_id", "")),
                    str(record.get("action", "")),
                    str(record.get("before_sha256", "")),
                    str(record.get("after_sha256", "")),
                    str(record.get("checkpoint_path", "")),
                    str(record.get("metrics_json", "{}")),
                    str(record.get("approval_source", "user")),
                    created,
                ),
            )
            self._conn.commit()

    def list_component_history(
        self, component_id: str | None = None, assembly_id: str | None = None, limit: int = 200
    ) -> list[dict]:
        with self._lock:
            if component_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM component_history WHERE component_id = ? ORDER BY created_at DESC LIMIT ?",
                    (component_id, limit),
                ).fetchall()
            elif assembly_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM component_history WHERE assembly_id = ? ORDER BY created_at DESC LIMIT ?",
                    (assembly_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM component_history ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def upsert_texture_set(self, record: dict) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO texture_sets (
                    id, target_id, uv_method, proxy_mesh_path, high_poly_sha256, resolution,
                    maps_json, generation_source, material_zones_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    target_id=excluded.target_id,
                    uv_method=excluded.uv_method,
                    proxy_mesh_path=excluded.proxy_mesh_path,
                    high_poly_sha256=excluded.high_poly_sha256,
                    resolution=excluded.resolution,
                    maps_json=excluded.maps_json,
                    generation_source=excluded.generation_source,
                    material_zones_json=excluded.material_zones_json,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["id"]),
                    str(record.get("target_id", "")),
                    str(record.get("uv_method", "existing_uv")),
                    str(record.get("proxy_mesh_path", "")),
                    str(record.get("high_poly_sha256", "")),
                    int(record.get("resolution", 2048)),
                    str(record.get("maps_json", "{}")),
                    str(record.get("generation_source", "ref_projection")),
                    str(record.get("material_zones_json", "{}")),
                    str(record.get("created_at") or now),
                    str(record.get("updated_at") or now),
                ),
            )
            self._conn.commit()

    def list_texture_sets(self, target_id: str | None = None, limit: int = 100) -> list[dict]:
        with self._lock:
            if target_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM texture_sets WHERE target_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (target_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM texture_sets ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]
