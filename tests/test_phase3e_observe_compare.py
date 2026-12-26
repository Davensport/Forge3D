"""Unit tests for the 3-stage Observe-Then-Compare local VLM inspection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from forge3d.core.models import AssetCategory
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import FindingSeverity, FindingSourceType, InspectionFinding
from forge3d.inspection.scoring import compute_quality_scorecard
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.base import VisionBackendAdapter
from forge3d.vision.observe_compare import (
    ObservationCache,
    ObservedComponent,
    SingleImageObservation,
    StoredObservation,
    _crop_to_full_bbox,
    _deduplicate_findings,
    deterministic_compare_observations,
    observe_single_image,
    run_observe_then_compare,
)


def test_observation_cache_hits_and_invalidation(tmp_path: Path) -> None:
    cache = ObservationCache(tmp_path / "cache")
    k1 = cache.make_key(
        image_sha256="abc",
        model_id="qwen3-vl-8b-gguf-q8",
        prompt_version="obs_v1",
        category="prop",
        image_role="clay",
        view_name="left",
        region_context="full_view",
        config={"temperature": 0.1},
    )
    assert cache.get(k1) is None
    assert cache.misses == 1

    obs = SingleImageObservation(
        summary="Clean panel.",
        detail_definition_level="high",
        components=[
            ObservedComponent(name="front panel", status="present"),
            ObservedComponent(name="lock plate", status="present"),
        ],
    )
    cache.put(k1, obs)
    hit = cache.get(k1)
    assert hit is not None and hit.summary == "Clean panel."
    assert cache.hits == 1

    # Different prompt version / model ID / image hash must miss
    k2 = cache.make_key(
        image_sha256="abc",
        model_id="qwen3-vl-8b-gguf-q8",
        prompt_version="obs_v2",
        category="prop",
        image_role="clay",
        view_name="left",
        region_context="full_view",
        config={"temperature": 0.1},
    )
    assert k2 != k1
    assert cache.get(k2) is None


def _mk_obs(role: str, view: str, comps: list[ObservedComponent], reg: str = "full_view") -> StoredObservation:
    padded = list(comps)
    while len(padded) < 2:
        padded.append(ObservedComponent(name=f"main body {len(padded)}", status="present"))
    return StoredObservation(
        obs_key=f"{role}_{view}_{reg}",
        image_path=f"{role}_{view}.png",
        image_sha256="0" * 64,
        image_role=role,  # type: ignore[arg-type]
        view_name=view,
        region_context=reg,
        model_id="test",
        observation=SingleImageObservation(summary="obs", components=padded),
    )


def test_deterministic_compare_asymmetry_preserved_vs_duplicated_vs_fused() -> None:
    # 1. Intentional asymmetry preserved (left-only side badge in BOTH ref and clay)
    preserved = [
        _mk_obs("reference", "left", [ObservedComponent(name="side badge", status="present")]),
        _mk_obs("reference", "right", [ObservedComponent(name="side badge", status="absent")]),
        _mk_obs("clay", "left", [ObservedComponent(name="side badge", status="present")]),
        _mk_obs("clay", "right", [ObservedComponent(name="side badge", status="absent")]),
    ]
    d_pres = deterministic_compare_observations(preserved)
    assert any(d.kind == "intentional_asymmetry_preserved" for d in d_pres)
    assert not any(d.kind in ("unintentional_symmetry", "lost_intentional_asymmetry") for d in d_pres)

    # 2. Unintentional symmetry (duplicated onto clay right)
    duped = [
        _mk_obs("reference", "left", [ObservedComponent(name="diamond emblem", status="present")]),
        _mk_obs("reference", "right", [ObservedComponent(name="diamond emblem", status="absent")]),
        _mk_obs("clay", "left", [ObservedComponent(name="diamond emblem", status="present")]),
        _mk_obs("clay", "right", [ObservedComponent(name="diamond emblem", status="present")]),
    ]
    d_dup = deterministic_compare_observations(duped)
    assert any(d.kind == "unintentional_symmetry" and d.view_name == "right" for d in d_dup)

    # 3. Missing component + fused geometry + occluded feature ignored
    mixed = [
        _mk_obs(
            "reference",
            "front",
            [
                ObservedComponent(name="fingers", status="present", component_separation="distinct"),
                ObservedComponent(name="plank grooves", status="present", surface_detail_quality="sharp"),
                ObservedComponent(name="rear latch", status="present", visibility="occluded"),
            ],
        ),
        _mk_obs(
            "clay",
            "front",
            [
                ObservedComponent(name="fingers", status="present", component_separation="fused"),
                ObservedComponent(name="plank grooves", status="absent", visibility="clear"),
                ObservedComponent(name="rear latch", status="unclear", visibility="occluded"),
            ],
        ),
    ]
    d_mix = deterministic_compare_observations(mixed)
    kinds = {d.kind for d in d_mix}
    assert "fused_geometry" in kinds
    assert "missing_component" in kinds
    # Occluded feature must NOT trigger missing_component
    assert not any(d.feature_name == "rear latch" for d in d_mix)


def test_crop_back_projection_and_deduplication() -> None:
    full = _crop_to_full_bbox([0.2, 0.4, 0.6, 0.8], [0.25, 0.5, 0.75, 1.0])
    assert full == [0.3, 0.6, 0.5, 0.8]

    f1 = InspectionFinding(
        category="extra_or_duplicated_component",
        region_label="Right Side Emblem",
        description="Duplicate emblem.",
        severity=FindingSeverity.HIGH,
        confidence=0.8,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare:t",
        view_name="right",
        verification_status="confirmed",
        supporting_evidence=["ev1"],
    )
    f2 = InspectionFinding(
        category="unintentional_symmetry",
        region_label="Right Side Emblem",
        description="Duplicate emblem seen in crop.",
        severity=FindingSeverity.MEDIUM,
        confidence=0.6,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare:t",
        view_name="right",
        verification_status="probable",
        supporting_evidence=["ev2"],
    )
    deduped = _deduplicate_findings([f2, f1])
    assert len(deduped) == 1
    assert deduped[0].verification_status == "confirmed"
    assert "ev1" in deduped[0].supporting_evidence and "ev2" in deduped[0].supporting_evidence


class _MockOCBackend(VisionBackendAdapter):
    backend_id = "mock_oc"
    display_name = "Mock OC"

    def __init__(self, reject_verdict: bool = False, zero_defects: bool = False) -> None:
        self.reject_verdict = reject_verdict
        self.zero_defects = zero_defects
        self.text_calls = 0
        self.img_calls = 0
        self.last_usage: dict[str, Any] = {"prompt_tokens": 100, "completion_tokens": 50, "grammar_fallback_used": False}

    def env_info(self) -> dict[str, Any]:
        return {"ok": True}

    def is_model_loaded(self, model_id: str | None = None) -> bool:
        return True

    def loaded_model_id(self) -> str:
        return "qwen3-vl-8b-gguf-q8"

    def load_model(self, entry, models_dir, **kwargs) -> dict[str, Any]:
        return {"load_seconds": 0.0}

    def unload_model(self) -> dict[str, Any]:
        return {"unloaded": True}

    def analyze_images(self, labeled_images, system_prompt, user_prompt, **kwargs) -> str:
        if not labeled_images:
            self.text_calls += 1
            if self.text_calls == 1:
                # Stage 2 semantic comparison
                if self.zero_defects:
                    return json.dumps({
                        "summary": "Matches cleanly.",
                        "facial_or_primary_completeness": "well_defined",
                        "suspected_findings": [],
                        "regions_of_interest": [],
                    })
                return json.dumps({
                    "summary": "Suspected defect on front.",
                    "facial_or_primary_completeness": "partial",
                    "suspected_findings": [
                        {
                            "category": "missing_component",
                            "region_label": "Front Latch",
                            "view_name": "front",
                            "region_context": "full_view",
                            "description": "Front latch appeared absent.",
                            "severity": "high",
                            "confidence": 0.78,
                            "bbox_2d_norm": [0.3, 0.3, 0.7, 0.7],
                            "supporting_evidence": ["stage1"],
                            "evidence_sources": ["stage2b_semantic"],
                        }
                    ],
                    "regions_of_interest": [],
                })
            # Stage 3 verdict
            return json.dumps({
                "verdict": "rejected" if self.reject_verdict else "confirmed",
                "rationale": "Contradicted by close-up." if self.reject_verdict else "Confirmed by close-up.",
                "adjusted_severity": "low" if self.reject_verdict else "high",
                "adjusted_confidence": 0.2 if self.reject_verdict else 0.9,
                "updated_description": "",
            })
        self.img_calls += 1
        assert len(labeled_images) == 1, "Stage 1/3 MUST send strictly 1 image per isolated call!"
        return json.dumps({
            "summary": "Single image observed.",
            "detail_definition_level": "high",
            "components": [
                {"name": "front latch", "status": "present", "visibility": "clear"},
                {"name": "main body", "status": "present", "visibility": "clear"},
            ],
            "surface_notes": [],
            "notable_asymmetric_or_unique_features": [],
            "floating_or_stray_artifacts_visible": False,
        })

    def request_cancel(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def emergency_stop(self) -> int:
        return 0


def test_stage3_rejection_and_zero_defect_negative_control(tmp_path: Path) -> None:
    ref = tmp_path / "ref.png"
    clay = tmp_path / "clay.png"
    Image.new("RGBA", (128, 128), (150, 150, 150, 255)).save(ref)
    Image.new("RGBA", (128, 128), (128, 128, 128, 255)).save(clay)
    ren = InspectionRenderResult(
        cache_key="k",
        output_dir=tmp_path,
        cameras_json_path=tmp_path / "cameras.json",
        resolution=128,
        views=["front"],
        passes=["clay"],
        files={"front": {"clay": str(clay)}},
        cameras={},
        normalization={},
    )
    entry = get_model_entry("qwen3-vl-8b-gguf-q8")
    assert entry is not None

    # 1. Stage 3 rejects a false positive finding while keeping audit record
    b_rej = _MockOCBackend(reject_verdict=True)
    out_rej = run_observe_then_compare(
        backend=b_rej,
        entry=entry,
        models_dir=tmp_path,
        category=AssetCategory.PROP,
        reference_paths={"front": ref},
        render_result=ren,
        cache_dir=tmp_path / "oc_cache",
    )
    assert len(out_rej.findings) == 0
    assert len(out_rej.verification_records) == 1
    assert out_rej.verification_records[0].verdict == "rejected"
    assert out_rej.verification_records[0].promoted_to_report is False
    # Second run hits ObservationCache for Stage 1!
    b_rej2 = _MockOCBackend(zero_defects=True)
    out_cached = run_observe_then_compare(
        backend=b_rej2,
        entry=entry,
        models_dir=tmp_path,
        category=AssetCategory.PROP,
        reference_paths={"front": ref},
        render_result=ren,
        cache_dir=tmp_path / "oc_cache",
    )
    assert out_cached.cache_hits > 0
    assert len(out_cached.findings) == 0

    # Rejected findings must NOT penalize scorecard
    rejected_f = InspectionFinding(
        category="missing_component",
        region_label="Front Latch",
        description="Rejected.",
        severity=FindingSeverity.CRITICAL,
        confidence=0.9,
        source_type=FindingSourceType.AI_VISUAL_INFERENCE,
        detection_method="observe_compare:t",
        verification_status="rejected",
    )
    sc = compute_quality_scorecard(None, None, [rejected_f], vision_ran=True)
    assert sc.get("feature_completeness").value == 100.0  # type: ignore[union-attr]
