"""Atomic persistent storage for versioned Phase 3 inspection reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from forge3d.config.settings import atomic_write_text
from forge3d.core.models import utc_now_iso
from forge3d.inspection.schemas import FindingSeverity, FindingStatus, InspectionReport
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.project.manager import ProjectManager

logger = logging.getLogger(__name__)


def inspections_root_for_project(project: ProjectManager) -> Path:
    d = project.root_dir / "inspections"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_inspection_report(
    report: InspectionReport,
    project: ProjectManager | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Persist an inspection report atomically to JSON and index it in project.db when available."""
    report.updated_at = utc_now_iso()
    if output_dir is not None:
        rdir = Path(output_dir) / report.report_id
    elif project is not None:
        rdir = inspections_root_for_project(project) / report.report_id
    else:
        raise ValueError("Either project or output_dir must be provided to save_inspection_report.")
    rdir.mkdir(parents=True, exist_ok=True)
    json_path = rdir / "report.json"
    atomic_write_text(json_path, json.dumps(report.model_dump(mode="json"), indent=2), keep_backup=True)

    if project is not None:
        crit_cnt = sum(
            1
            for f in report.findings
            if f.severity in (FindingSeverity.CRITICAL, FindingSeverity.HIGH) and f.status != FindingStatus.DISMISSED
        )
        project.db.upsert_inspection(
            report_id=report.report_id,
            mesh_path=report.mesh_path,
            mesh_hash=report.mesh_sha256,
            category=report.asset_category.value,
            mode=report.inspection_mode,
            report_json_path=str(json_path),
            finding_count=len(report.findings),
            critical_count=crit_cnt,
            vision_status=report.vision_status,
            created_at=report.created_at,
            updated_at=report.updated_at,
        )
    return json_path


def load_inspection_report(json_path: str | Path) -> InspectionReport:
    p = Path(json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return InspectionReport.model_validate(raw)


def list_project_reports(project: ProjectManager, limit: int = 50) -> list[tuple[dict, InspectionReport | None]]:
    rows = project.db.list_inspections(limit=limit)
    out: list[tuple[dict, InspectionReport | None]] = []
    for row in rows:
        p = Path(row["report_json_path"])
        rep: InspectionReport | None = None
        if p.exists():
            try:
                rep = load_inspection_report(p)
            except Exception as exc:
                logger.warning("Failed reading inspection report %s: %s", p, exc)
        out.append((row, rep))
    return out


def update_finding_review_state(
    report: InspectionReport,
    finding_id: str,
    new_status: FindingStatus,
    reviewer_notes: str = "",
    project: ProjectManager | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Update a finding's review status without regenerating the 3D model, recomputing scorecard."""
    found = next((f for f in report.findings if f.id == finding_id), None)
    if found is None:
        raise KeyError(f"Finding '{finding_id}' not found in report '{report.report_id}'.")
    found.status = new_status
    if reviewer_notes:
        found.reviewer_notes = reviewer_notes
    report.scorecard = compute_quality_scorecard(
        geo=report.geometry,
        comparison=report.comparison,
        findings=report.findings,
        vision_ran=(report.vision_status == "completed"),
    )
    return save_inspection_report(report, project=project, output_dir=output_dir)
