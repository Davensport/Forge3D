"""Advisory read-only interfaces preparing Phase 3 inspection data for future Phase 4 / 4.5 agents."""

from __future__ import annotations

from dataclasses import dataclass, field

from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingStatus,
    InspectionFinding,
    InspectionReport,
    ReportComparisonDiff,
)
from forge3d.inspection.scoring import compare_inspection_reports

_SEVERITY_RANK: dict[FindingSeverity, int] = {
    FindingSeverity.CRITICAL: 5,
    FindingSeverity.HIGH: 4,
    FindingSeverity.MEDIUM: 3,
    FindingSeverity.LOW: 2,
    FindingSeverity.INFORMATIONAL: 1,
}


def select_highest_priority_defect(
    report: InspectionReport,
    exclude_ids: set[str] | None = None,
) -> InspectionFinding | None:
    """Select the highest-priority actionable finding (never executes any modification)."""
    skip = exclude_ids or set()
    candidates = [
        f
        for f in report.findings
        if f.id not in skip
        and f.status not in (FindingStatus.DISMISSED, FindingStatus.RESOLVED)
        and not f.insufficient_evidence
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(f.severity, 0),
            1 if f.confirmed_defect else 0,
            f.confidence,
        ),
        reverse=True,
    )
    return candidates[0]


def select_affected_region(report: InspectionReport, finding: InspectionFinding) -> AssetRegion | None:
    if finding.region_id:
        match = next((r for r in report.regions if r.region_id == finding.region_id), None)
        if match is not None:
            return match
    if finding.region_label:
        lbl = finding.region_label.lower()
        return next((r for r in report.regions if r.label.lower() == lbl), None)
    return None


def evaluate_before_after(
    before_report: InspectionReport,
    after_report: InspectionReport,
    before_label: str = "Before",
    after_label: str = "After",
) -> ReportComparisonDiff:
    return compare_inspection_reports(before_report, after_report, before_label=before_label, after_label=after_label)


def detect_regression(diff: ReportComparisonDiff) -> bool:
    """Return True if any measurable quality indicator regressed materially."""
    return len(diff.regressions) > 0


def identify_reconstruction_candidates(report: InspectionReport) -> list[AssetRegion]:
    """Identify localized regions best suited for independent high-res Phase 4.5 reconstruction."""
    flagged_ids: set[str] = {
        f.region_id
        for f in report.findings
        if f.region_id
        and f.status != FindingStatus.DISMISSED
        and f.severity in (FindingSeverity.CRITICAL, FindingSeverity.HIGH, FindingSeverity.MEDIUM)
    }
    candidates: list[AssetRegion] = []
    for reg in report.regions:
        if reg.suitable_for_regional_reconstruction or reg.region_id in flagged_ids:
            candidates.append(reg)
    return candidates


@dataclass
class CorrectionAttemptTracker:
    """Tracks repeated failed correction attempts per region/finding to prevent infinite agent loops."""

    max_attempts_per_target: int = 3
    attempts: dict[str, int] = field(default_factory=dict)

    def record_attempt(self, target_key: str, succeeded: bool) -> int:
        if succeeded:
            self.attempts.pop(target_key, None)
            return 0
        count = self.attempts.get(target_key, 0) + 1
        self.attempts[target_key] = count
        return count

    def is_stalled(self, target_key: str) -> bool:
        return self.attempts.get(target_key, 0) >= self.max_attempts_per_target
