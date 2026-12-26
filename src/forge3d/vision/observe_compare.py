"""3-Stage Observe-Then-Compare local VLM inspection pipeline.

Eliminates multi-image cross-attention prior leakage and strict-schema `findings: []`
shortcuts by separating perception from comparison and verification:

  Stage 1 — Independent Visual Observation (1 image per isolated call, cached)
  Stage 2 — Structured Comparison (2A deterministic + 2B text-only semantic diff)
  Stage 3 — Targeted Verification (non-leading single-image close-up re-observation,
            deterministic cross-checks, dedup, and depth-aware 2D→3D localization)

Strictly generalizable (no benchmark names, hardcoded defects, or asset-specific answers).
Strictly advisory & read-only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from forge3d.config.settings import atomic_write_text
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.regional import RegionalCropSpec, _save_crop, propose_regional_inspection_crops
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderResult, render_region_closeup_for_mesh
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
    ReferenceComparisonSummary,
)
from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionMalformedOutputError,
    VisionOOMError,
)
from forge3d.vision.inspector import _ALLOWED_SUGGESTED_TOOLS, _GENERIC_REGION_LABELS, _normalize_bbox

logger = logging.getLogger(__name__)

OBS_PROMPT_VERSION = "obs_v2"
DIFF_PROMPT_VERSION = "diff_v1"
VERIFY_PROMPT_VERSION = "verify_v1"

FeatureStatus = Literal[
    "present",
    "absent",
    "unclear",
    "occluded",
    "outside_visible_area",
    "not_applicable",
]
SurfaceDetailQuality = Literal[
    "sharp",
    "moderate",
    "smoothed",
    "fused",
    "absent",
    "unclear",
    "not_applicable",
]
ComponentSeparation = Literal[
    "distinct",
    "partially_fused",
    "fused",
    "not_applicable",
    "unclear",
]
VerificationStatus = Literal["confirmed", "probable", "uncertain", "rejected"]

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "left", "right", "upper", "lower", "front",
    "back", "side", "panel", "area", "region", "detail", "details", "surface", "feature",
    "features", "part", "section", "view", "crop", "clay", "render", "reference", "model",
    "object", "shape", "visible", "small", "large", "top", "bottom", "center", "central",
    "body", "main", "of", "on", "in", "to", "a", "an",
    # Color/material words differ naturally between colored references and untextured clay
    "brown", "brass", "gold", "golden", "silver", "blue", "teal", "green", "red", "orange",
    "yellow", "dark", "light", "gray", "grey", "black", "white", "wooden", "wood", "metal",
    "metallic", "leather", "painted", "textured", "colored", "untextured", "neutral",
}

_SIGNIFICANT_DEFECT_CATEGORIES = {
    "missing_component",
    "missing_feature",
    "extra_or_duplicated_component",
    "asymmetry_duplication",
    "unintentional_symmetry",
    "lost_intentional_asymmetry",
    "fused_geometry",
    "hands_fingers",
    "anatomical_deficiency",
    "facial_features",
    "incorrect_proportion",
    "incorrect_placement",
    "construction_detail",
    "lost_surface_detail",
    "simplified_feature",
}


# ---------------------------------------------------------------------------
# Stage 1, Stage 2, and Stage 3 Pydantic schemas
# ---------------------------------------------------------------------------

class ObservedComponent(BaseModel):
    """One neutrally observed anatomical or structural feature inside a single image."""

    name: str = Field(min_length=1, max_length=100)
    status: FeatureStatus
    count: int | None = Field(default=None, ge=0, le=999)
    relative_position: str = Field(default="", max_length=120)
    shape_and_proportion: str = Field(default="", max_length=180)
    surface_detail_quality: SurfaceDetailQuality = "unclear"
    component_separation: ComponentSeparation = "not_applicable"
    visibility: Literal["clear", "partial", "occluded", "outside_frame"] = "clear"
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    bbox_2d_norm: list[float] | None = None
    notes: str = Field(default="", max_length=260)


class SingleImageObservation(BaseModel):
    """Structured neutral inventory produced from ONE isolated image (zero cross-image context)."""

    summary: str = Field(min_length=3, max_length=600)
    detail_definition_level: Literal["high", "moderate", "low", "unclear"] = "moderate"
    components: list[ObservedComponent] = Field(min_length=2, max_length=12)
    surface_notes: list[str] = Field(default_factory=list)
    notable_asymmetric_or_unique_features: list[str] = Field(default_factory=list)
    floating_or_stray_artifacts_visible: bool = False


class StoredObservation(BaseModel):
    """Observation paired with image/view/region provenance and cache metadata."""

    obs_key: str
    image_path: str
    image_sha256: str
    image_role: Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"]
    view_name: str
    region_context: str = "full_view"
    crop_bbox_norm_render: list[float] | None = None
    model_id: str
    prompt_version: str = OBS_PROMPT_VERSION
    cache_hit: bool = False
    inference_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    observation: SingleImageObservation


class DeterministicDiffItem(BaseModel):
    """Rule-based observation discrepancy or preserved-asymmetry note produced in Stage 2A."""

    kind: Literal[
        "missing_component",
        "extra_or_duplicated_component",
        "unintentional_symmetry",
        "lost_intentional_asymmetry",
        "intentional_asymmetry_preserved",
        "count_mismatch",
        "fused_geometry",
        "lost_surface_detail",
        "floating_artifact_signal",
    ]
    feature_name: str
    view_name: str
    region_context: str = "full_view"
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    description: str
    evidence: list[str] = Field(default_factory=list)
    bbox_2d_norm_local: list[float] | None = None
    crop_bbox_norm_render: list[float] | None = None


class SuspectedFinding(BaseModel):
    """Candidate geometric finding emitted by Stage 2 before Stage 3 verification."""

    category: str = Field(min_length=1, max_length=64)
    region_label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    region_context: str = Field(default="full_view", max_length=120)
    description: str = Field(min_length=3, max_length=1200)
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    bbox_2d_norm: list[float] | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    evidence_sources: list[str] = Field(default_factory=list)
    recommended_correction: str = Field(default="", max_length=600)
    suggested_blender_tool: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def _validate_fields(self) -> "SuspectedFinding":
        self.view_name = self.view_name.strip().lower()
        self.region_label = self.region_label.strip()
        if self.bbox_2d_norm is not None and self.region_label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(f"Finding with bbox_2d_norm cannot use generic region_label '{self.region_label}'.")
        if self.bbox_2d_norm is not None and self.view_name == "multi_view":
            raise ValueError("Finding with bbox_2d_norm must specify a single rendered view, not 'multi_view'.")
        return self


class Stage2Region(BaseModel):
    label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(min_length=1, max_length=40)
    bbox_2d_norm: list[float] = Field(min_length=4, max_length=4)
    suitable_for_regional_reconstruction: bool = False
    rationale: str = ""

    @model_validator(mode="after")
    def _validate_region(self) -> "Stage2Region":
        self.view_name = self.view_name.strip().lower()
        self.label = self.label.strip()
        if self.label.lower() in _GENERIC_REGION_LABELS:
            raise ValueError(f"Region label must be specific, not '{self.label}'.")
        return self


class Stage2ComparisonResponse(BaseModel):
    summary: str = Field(default="", max_length=1000)
    facial_or_primary_completeness: Literal[
        "well_defined", "partial", "poor", "not_applicable", "uncertain"
    ] = "uncertain"
    suspected_findings: list[SuspectedFinding] = Field(default_factory=list)
    regions_of_interest: list[Stage2Region] = Field(default_factory=list)


class VerificationVerdictResponse(BaseModel):
    verdict: VerificationStatus
    rationale: str = Field(min_length=3, max_length=600)
    adjusted_severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    adjusted_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    updated_description: str = Field(default="", max_length=1000)


class VerificationRecord(BaseModel):
    """Audit record preserving every Stage 3 verdict including rejected false positives."""

    finding_region: str
    finding_category: str
    view_name: str
    initial_severity: str
    initial_description: str
    verdict: VerificationStatus
    rationale: str
    verification_method: str  # closeup_render_reobserve | native_crop_reobserve | deterministic_cross_check
    clay_crop_path: str = ""
    ref_crop_path: str = ""
    promoted_to_report: bool = True
    evidence_provenance: list[str] = Field(default_factory=list)


@dataclass
class ObserveCompareOutcome:
    model_id: str
    backend_id: str
    summary: str = ""
    completeness_label: str = "uncertain"
    findings: list[InspectionFinding] = field(default_factory=list)
    regions: list[AssetRegion] = field(default_factory=list)
    observations: list[StoredObservation] = field(default_factory=list)
    deterministic_diffs: list[DeterministicDiffItem] = field(default_factory=list)
    verification_records: list[VerificationRecord] = field(default_factory=list)
    load_seconds: float = 0.0
    stage1_seconds: float = 0.0
    stage2_seconds: float = 0.0
    stage3_seconds: float = 0.0
    inference_seconds: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries_used: int = 0
    grammar_fallback_used: bool = False
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    raw_stage2_response: str = ""


# ---------------------------------------------------------------------------
# Generalizable Observation Cache
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ObservationCache:
    """Content-addressed disk cache for isolated Stage 1 single-image observations."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = (cache_dir / "observations") if cache_dir is not None else None
        self.hits = 0
        self.misses = 0

    def make_key(
        self,
        *,
        image_sha256: str,
        model_id: str,
        prompt_version: str,
        category: str,
        image_role: str,
        view_name: str,
        region_context: str,
        config: dict[str, Any] | None = None,
    ) -> str:
        payload = {
            "image_sha256": image_sha256,
            "model_id": model_id,
            "prompt_version": prompt_version,
            "category": category,
            "image_role": image_role,
            "view_name": view_name,
            "region_context": region_context,
            "config": config or {},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> SingleImageObservation | None:
        if self.cache_dir is None:
            return None
        p = self.cache_dir / f"{key}.json"
        if not p.exists():
            self.misses += 1
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            obs = SingleImageObservation.model_validate(data)
            self.hits += 1
            return obs
        except Exception:
            self.misses += 1
            return None

    def put(self, key: str, obs: SingleImageObservation) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.cache_dir / f"{key}.json", obs.model_dump_json(indent=2), keep_backup=False)


# ---------------------------------------------------------------------------
# JSON Parsing Helpers
# ---------------------------------------------------------------------------

def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if not cleaned:
        raise VisionMalformedOutputError("Model returned an empty response.")
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        raise VisionMalformedOutputError("Model returned only reasoning text without JSON.")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VisionMalformedOutputError(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise VisionMalformedOutputError("Expected a JSON object.")
    return data


def _build_stage2_schema(valid_views: list[str]) -> dict[str, Any]:
    schema = Stage2ComparisonResponse.model_json_schema()
    defs = schema.get("$defs") or {}
    fp = defs.get("SuspectedFinding", {}).get("properties", {})
    if "view_name" in fp:
        fp["view_name"] = {"type": "string", "enum": list(valid_views) + ["multi_view"]}
    rp = defs.get("Stage2Region", {}).get("properties", {})
    if "view_name" in rp:
        rp["view_name"] = {"type": "string", "enum": list(valid_views)}
    return schema


# ---------------------------------------------------------------------------
# Category-Aware Stage 1 Prompts (strictly neutral, zero asset hints)
# ---------------------------------------------------------------------------

_STAGE1_CHECKLISTS: dict[AssetCategory, list[str]] = {
    AssetCategory.CHARACTER: [
        "head and face structure",
        "eyes and eyelids",
        "nose and nostrils",
        "mouth and lips",
        "ears",
        "hair mass and strand clumping",
        "facial hair if visible",
        "torso and clothing layers",
        "hands and finger separation",
        "limbs and proportions",
        "footwear/boots",
        "straps, belts, pouches, or attached accessories",
        "any single-sided or asymmetric feature",
    ],
    AssetCategory.ORGANIC: [
        "overall anatomy and silhouette",
        "head, snout, brow, and jaw",
        "eyes and eyelids",
        "mouth, lips, or teeth",
        "nostrils",
        "horns, crests, or head appendages",
        "surface scales, ridges, or organic texture relief",
        "limbs and digit/claw separation",
        "tail continuity",
        "spines or dorsal protrusions",
        "harnesses, straps, or armor pieces",
        "any single-sided or asymmetric feature",
    ],
    AssetCategory.PROP: [
        "main body shape and proportions",
        "lid, cover, or upper section",
        "panel boundaries, horizontal or vertical seams, and plank grooves",
        "reinforcement bands, trims, or frame borders",
        "fasteners or rivets (count and regularity)",
        "central lock, latch, keyhole, or front emblem",
        "side handles or rings and mounting brackets",
        "rear hinges or mounting hardware",
        "upper-panel emblems, bosses, gems, or decorative relief",
        "feet or base supports",
        "any single-sided or asymmetric feature",
    ],
    AssetCategory.PRECISION: [
        "straight edges and flatness",
        "curved surfaces and smoothness",
        "panel gaps and seams",
        "mechanical alignment and symmetry",
        "fasteners, bolts, or rivets",
        "protruding ports, bosses, antennas, or latches",
        "cutouts, slots, or notches",
        "handles, brackets, or hinges",
        "any single-sided or asymmetric feature",
    ],
}

_STAGE1_SYSTEM = (
    "You are an objective, strictly factual 3D visual observer inspecting ONE SINGLE image in isolation. "
    "Describe ONLY what is genuinely visible in this image. Do NOT guess hidden sides, do NOT reference any other image, "
    "and do NOT invent missing or extra features. Respond ONLY with valid JSON matching the schema."
)


def build_stage1_prompt(
    category: AssetCategory,
    image_role: str,
    view_name: str,
    region_context: str = "full_view",
) -> str:
    checklist = "\n".join(f"- {item}" for item in _STAGE1_CHECKLISTS[category])
    is_clay = "clay" in image_role
    medium_note = (
        "This is an UNTEXTURED neutral gray clay 3D render. Evaluate 3D sculpted geometry, relief, grooves, "
        "separation, and silhouettes ONLY. Ignore missing color, paint, albedo, or lighting darkness."
        if is_clay
        else "This is a colored/textured REFERENCE image. Record its visible 3D structural components, seams, "
        "grooves, separation, counts, and decorative raised emblems (distinct from flat color patterns)."
    )
    side_note = (
        "Anatomical LEFT (+X) side view." if view_name == "left"
        else ("Anatomical RIGHT (-X) side view." if view_name == "right" else f"View: {view_name.upper()}.")
    )
    return (
        f"Profile: {category.value.upper()} | {side_note} | Region: {region_context}\n"
        f"{medium_note}\n\n"
        "Inspect these applicable elements strictly for THIS image:\n"
        f"{checklist}\n\n"
        "STATUS RULES:\n"
        "- 'present': clearly visible in this image.\n"
        "- 'absent': the area where this feature would appear IS clearly visible and EMPTY/SMOOTH with no such feature.\n"
        "- 'unclear': lighting, shadow, or resolution prevents certainty.\n"
        "- 'occluded': blocked by another part of the object.\n"
        "- 'outside_visible_area': not in this camera angle or crop.\n"
        "- 'not_applicable': irrelevant for this asset type/view.\n"
        "Record exact normalized [x0, y0, x1, y1] bboxes (0..1, top-left origin) for key visible features when clear, else null.\n"
        "REQUIRED: Populate 'components' with 4 to 10 concise structural entries covering key applicable checklist items "
        "(use geometric names without color/material adjectives, e.g. 'shoulder armor', 'plank grooves', 'upper emblem', 'fingers'). "
        "Populate 'component_separation' carefully for digits/claws/prongs, and use status='absent' when a clearly visible "
        "surface area lacks that expected structural element.\n"
        "Specifically note any decorative emblem, boss, gem, pouch, shoulder piece, or hardware in "
        "'notable_asymmetric_or_unique_features' when present on this side/panel.\n"
        "Set 'floating_or_stray_artifacts_visible' true ONLY if tiny detached dots/islands appear outside the main silhouette.\n"
        "Also list 1 concise 'surface_notes' entry describing whether grooves/seams/scales/digits are crisp, smoothed, or fused."
    )


# ---------------------------------------------------------------------------
# Stage 1 Execution
# ---------------------------------------------------------------------------

def observe_single_image(
    *,
    backend: VisionBackendAdapter,
    cache: ObservationCache,
    model_id: str,
    image_path: Path,
    category: AssetCategory,
    image_role: Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"],
    view_name: str,
    region_context: str = "full_view",
    crop_bbox_norm_render: list[float] | None = None,
    max_retries: int = 1,
    cancel_event: threading.Event | None = None,
    prompt_override: str | None = None,
    prompt_version: str = OBS_PROMPT_VERSION,
) -> tuple[StoredObservation, int, bool]:
    """Run one fresh, isolated single-image observation call (cached by content + config)."""
    img_hash = _sha256_file(image_path)
    obs_cfg = {"max_tokens": 2048, "temperature": 0.1, "presence_penalty": 0.0}
    key = cache.make_key(
        image_sha256=img_hash,
        model_id=model_id,
        prompt_version=prompt_version,
        category=category.value,
        image_role=image_role,
        view_name=view_name,
        region_context=region_context,
        config=obs_cfg,
    )
    cached = cache.get(key)
    if cached is not None:
        return (
            StoredObservation(
                obs_key=key,
                image_path=str(image_path),
                image_sha256=img_hash,
                image_role=image_role,
                view_name=view_name,
                region_context=region_context,
                crop_bbox_norm_render=crop_bbox_norm_render,
                model_id=model_id,
                prompt_version=prompt_version,
                cache_hit=True,
                observation=cached,
            ),
            0,
            False,
        )

    user_prompt = prompt_override or build_stage1_prompt(category, image_role, view_name, region_context)
    schema = SingleImageObservation.model_json_schema()
    label = f"{image_role} - {view_name.upper()} ({region_context})"

    last_err: Exception | None = None
    retries = 0
    gfb = False
    t0 = time.monotonic()
    for attempt in range(max_retries + 1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Stage 1 observation cancelled.")
        p_try = user_prompt
        if attempt > 0:
            retries = attempt
            p_try += f"\n\nPrevious output failed validation ({last_err}). Return ONLY valid JSON matching the schema."
        try:
            raw = backend.analyze_images(
                [(label, image_path)],
                _STAGE1_SYSTEM,
                p_try,
                json_schema=schema,
                max_tokens=2048,
                temperature=0.1 if attempt == 0 else 0.0,
                cancel_event=cancel_event,
            )
            data = _extract_json_dict(raw)
            obs = SingleImageObservation.model_validate(data)
            usage = getattr(backend, "last_usage", None) or {}
            gfb = bool(usage.get("grammar_fallback_used", False))
            cache.put(key, obs)
            return (
                StoredObservation(
                    obs_key=key,
                    image_path=str(image_path),
                    image_sha256=img_hash,
                    image_role=image_role,
                    view_name=view_name,
                    region_context=region_context,
                    crop_bbox_norm_render=crop_bbox_norm_render,
                    model_id=model_id,
                    prompt_version=prompt_version,
                    cache_hit=False,
                    inference_seconds=round(time.monotonic() - t0, 3),
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    observation=obs,
                ),
                retries,
                gfb,
            )
        except (VisionOOMError, VisionCancelledError):
            raise
        except (VisionMalformedOutputError, ValidationError) as exc:
            last_err = exc
            logger.warning("Stage 1 malformed observation (%s/%s, attempt %d): %s", view_name, region_context, attempt + 1, exc)

    raise VisionMalformedOutputError(f"Stage 1 observation failed for {view_name}/{region_context}: {last_err}")


# ---------------------------------------------------------------------------
# Stage 2A — Deterministic Observation Diff
# ---------------------------------------------------------------------------

def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in _STOP_WORDS}


def _names_match(a: str, b: str) -> bool:
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta or not tb:
        return a.strip().lower() == b.strip().lower()
    if ta == tb:
        return True
    inter = len(ta & tb)
    return inter >= 1 and (inter / max(1, min(len(ta), len(tb)))) >= 0.6


def _find_matching_component(target: ObservedComponent, pool: list[ObservedComponent]) -> ObservedComponent | None:
    low = target.name.strip().lower()
    for c in pool:
        if c.name.strip().lower() == low:
            return c
    for c in pool:
        if _names_match(target.name, c.name):
            return c
    return None


def deterministic_compare_observations(
    observations: list[StoredObservation],
    geometry: GeometryInspectionResult | None = None,
) -> list[DeterministicDiffItem]:
    """Compare independent Stage 1 observations deterministically (counts, presence, fusion, L/R asymmetry)."""
    diffs: list[DeterministicDiffItem] = []

    # Group matched (view_name, region_context) pairs
    by_slot: dict[tuple[str, str], dict[str, StoredObservation]] = {}
    for st in observations:
        side = "ref" if "ref" in st.image_role else "clay"
        key = (st.view_name, st.region_context)
        by_slot.setdefault(key, {})[side] = st

    # 1. Same-view / same-crop comparisons
    for (vname, reg_ctx), pair in by_slot.items():
        r_st = pair.get("ref")
        c_st = pair.get("clay")
        if r_st is None or c_st is None:
            continue
        r_obs = r_st.observation
        c_obs = c_st.observation

        for rc in r_obs.components:
            cc = _find_matching_component(rc, c_obs.components)
            if cc is None:
                continue
            if rc.status == "present" and cc.status == "absent" and cc.visibility == "clear":
                diffs.append(
                    DeterministicDiffItem(
                        kind="missing_component",
                        feature_name=rc.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="high",
                        description=f"'{rc.name}' is clearly present in reference ({vname}/{reg_ctx}) but observed absent in clay render.",
                        evidence=[f"ref:{rc.status}({rc.visibility})", f"clay:{cc.status}({cc.visibility})"],
                        bbox_2d_norm_local=rc.bbox_2d_norm or cc.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                    )
                )
            elif rc.status == "absent" and cc.status == "present" and rc.visibility == "clear" and cc.visibility == "clear":
                diffs.append(
                    DeterministicDiffItem(
                        kind="extra_or_duplicated_component",
                        feature_name=cc.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="high",
                        description=f"'{cc.name}' is observed present in clay render ({vname}/{reg_ctx}) where reference shows it absent.",
                        evidence=[f"ref:{rc.status}({rc.visibility})", f"clay:{cc.status}({cc.visibility})"],
                        bbox_2d_norm_local=cc.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                    )
                )
            elif (
                rc.status == "present"
                and cc.status == "present"
                and rc.count is not None
                and cc.count is not None
                and rc.count != cc.count
                and rc.visibility == "clear"
                and cc.visibility == "clear"
            ):
                diffs.append(
                    DeterministicDiffItem(
                        kind="count_mismatch",
                        feature_name=rc.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="medium",
                        description=f"Component count mismatch for '{rc.name}' ({vname}/{reg_ctx}): reference={rc.count}, clay={cc.count}.",
                        evidence=[f"ref_count={rc.count}", f"clay_count={cc.count}"],
                        bbox_2d_norm_local=cc.bbox_2d_norm or rc.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                    )
                )

            if (
                rc.component_separation == "distinct"
                and cc.component_separation in ("fused", "partially_fused")
                and cc.visibility == "clear"
            ):
                diffs.append(
                    DeterministicDiffItem(
                        kind="fused_geometry",
                        feature_name=rc.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="high" if cc.component_separation == "fused" else "medium",
                        description=f"'{rc.name}' shows distinct separation in reference but appears {cc.component_separation} in clay ({vname}/{reg_ctx}).",
                        evidence=[f"ref_sep={rc.component_separation}", f"clay_sep={cc.component_separation}"],
                        bbox_2d_norm_local=cc.bbox_2d_norm or rc.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                    )
                )

            if (
                rc.surface_detail_quality == "sharp"
                and cc.surface_detail_quality in ("smoothed", "absent", "fused")
                and cc.visibility == "clear"
            ):
                diffs.append(
                    DeterministicDiffItem(
                        kind="lost_surface_detail",
                        feature_name=rc.name,
                        view_name=vname,
                        region_context=reg_ctx,
                        severity="medium",
                        description=f"'{rc.name}' shows sharp relief/detail in reference but appears {cc.surface_detail_quality} in clay ({vname}/{reg_ctx}).",
                        evidence=[f"ref_detail={rc.surface_detail_quality}", f"clay_detail={cc.surface_detail_quality}"],
                        bbox_2d_norm_local=cc.bbox_2d_norm or rc.bbox_2d_norm,
                        crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                    )
                )

        if c_obs.floating_or_stray_artifacts_visible:
            ev = ["clay_observation:floating_or_stray_artifacts_visible=True"]
            if geometry and geometry.small_floater_count > 0:
                ev.append(f"geometry.small_floater_count={geometry.small_floater_count}")
            diffs.append(
                DeterministicDiffItem(
                    kind="floating_artifact_signal",
                    feature_name="Floating Artifacts",
                    view_name=vname,
                    region_context=reg_ctx,
                    severity="low" if (geometry and geometry.small_floater_count > 0) else "informational",
                    description=f"Potential small detached floating artifacts observed around the silhouette ({vname}/{reg_ctx}).",
                    evidence=ev,
                    crop_bbox_norm_render=c_st.crop_bbox_norm_render,
                )
            )

    # 2. Cross-view Anatomical LEFT (+X) vs RIGHT (-X) Asymmetry Checks (full_view only)
    ref_l = by_slot.get(("left", "full_view"), {}).get("ref")
    ref_r = by_slot.get(("right", "full_view"), {}).get("ref")
    clay_l = by_slot.get(("left", "full_view"), {}).get("clay")
    clay_r = by_slot.get(("right", "full_view"), {}).get("clay")

    if ref_l and ref_r and clay_l and clay_r:
        for side_present, side_absent, r_p, r_a, c_p, c_a in (
            ("left", "right", ref_l.observation, ref_r.observation, clay_l.observation, clay_r.observation),
            ("right", "left", ref_r.observation, ref_l.observation, clay_r.observation, clay_l.observation),
        ):
            for comp in r_p.components:
                if comp.status != "present" or comp.visibility != "clear":
                    continue
                other_r = _find_matching_component(comp, r_a.components)
                if other_r is None or other_r.status != "absent" or other_r.visibility != "clear":
                    continue
                # Intentional one-sided feature confirmed in references!
                clay_same = _find_matching_component(comp, c_p.components)
                clay_opp = _find_matching_component(comp, c_a.components)
                same_present = bool(clay_same and clay_same.status == "present")
                opp_present = bool(clay_opp and clay_opp.status == "present" and clay_opp.visibility == "clear")
                opp_absent = bool(clay_opp and clay_opp.status == "absent")

                if same_present and opp_present:
                    diffs.append(
                        DeterministicDiffItem(
                            kind="unintentional_symmetry",
                            feature_name=comp.name,
                            view_name=side_absent,
                            region_context="full_view",
                            severity="high",
                            description=(
                                f"Intentional one-sided feature '{comp.name}' (present ONLY on reference {side_present}, "
                                f"absent on reference {side_absent}) appears DUPLICATED on clay {side_absent} as well."
                            ),
                            evidence=[
                                f"ref_{side_present}:present",
                                f"ref_{side_absent}:absent",
                                f"clay_{side_present}:present",
                                f"clay_{side_absent}:present",
                            ],
                            bbox_2d_norm_local=clay_opp.bbox_2d_norm if clay_opp else None,
                        )
                    )
                elif not same_present and clay_same and clay_same.status == "absent" and clay_same.visibility == "clear":
                    diffs.append(
                        DeterministicDiffItem(
                            kind="lost_intentional_asymmetry",
                            feature_name=comp.name,
                            view_name=side_present,
                            region_context="full_view",
                            severity="high",
                            description=(
                                f"Intentional asymmetric feature '{comp.name}' (present ONLY on reference {side_present}) "
                                f"is observed ABSENT on clay {side_present}."
                            ),
                            evidence=[f"ref_{side_present}:present", f"ref_{side_absent}:absent", f"clay_{side_present}:absent"],
                            bbox_2d_norm_local=comp.bbox_2d_norm,
                        )
                    )
                elif same_present and opp_absent:
                    diffs.append(
                        DeterministicDiffItem(
                            kind="intentional_asymmetry_preserved",
                            feature_name=comp.name,
                            view_name=side_present,
                            region_context="full_view",
                            severity="informational",
                            description=(
                                f"Intentional asymmetry preserved: '{comp.name}' appears ONLY on {side_present} "
                                f"in both reference and clay renders (NOT a defect)."
                            ),
                            evidence=[f"ref_{side_present}:present", f"ref_{side_absent}:absent", f"clay_{side_present}:present", f"clay_{side_absent}:absent"],
                        )
                    )

    return diffs


# ---------------------------------------------------------------------------
# Stage 2B — Text-Only Semantic Comparison
# ---------------------------------------------------------------------------

_STAGE2_SYSTEM = (
    "You are an objective 3D asset QA analyst comparing INDEPENDENTLY collected visual observations "
    "(reference images vs untextured neutral gray clay 3D renders). You are NOT viewing images directly. "
    "Reason strictly from the structured observation JSON, deterministic diff notes, and geometry/silhouette metrics provided. "
    "STRICT RULES:\n"
    "1. Intentional asymmetry present in reference observations is CORRECT, never a defect.\n"
    "2. Never treat color, paint, albedo, texture, or lighting differences as geometry defects, and NEVER flag a "
    "feature as missing or asymmetric merely because a reference description used color/material words ('brown leather', 'brass', 'teal') "
    "that an untextured clay observation omitted.\n"
    "3. Match semantic synonyms across observations (e.g., 'gemstone' vs 'diamond emblem', 'plank grooves' vs 'horizontal seams').\n"
    "4. Only report discrepancies supported by clear reference vs clay observation differences. "
    "Do NOT infer defects from 'unclear', 'occluded', or 'outside_visible_area' observations.\n"
    "5. Zero findings is completely valid and expected when reference and clay geometry match.\n"
    "6. Output ONLY valid JSON matching the schema."
)


def _compact_obs_for_diff(observations: list[StoredObservation]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for st in observations:
        comps = [
            {
                "name": c.name,
                "status": c.status,
                **({"count": c.count} if c.count is not None else {}),
                **({"pos": c.relative_position} if c.relative_position else {}),
                **({"detail": c.surface_detail_quality} if c.surface_detail_quality not in ("unclear", "not_applicable") else {}),
                **({"sep": c.component_separation} if c.component_separation not in ("not_applicable", "unclear") else {}),
                **({"vis": c.visibility} if c.visibility != "clear" else {}),
                **({"bbox": c.bbox_2d_norm} if c.bbox_2d_norm else {}),
            }
            for c in st.observation.components
        ]
        out.append(
            {
                "role": st.image_role,
                "view": st.view_name,
                "region": st.region_context,
                "def_level": st.observation.detail_definition_level,
                "summary": st.observation.summary,
                "unique_asym": st.observation.notable_asymmetric_or_unique_features,
                "surface_notes": st.observation.surface_notes,
                "floaters_vis": st.observation.floating_or_stray_artifacts_visible,
                "components": comps,
            }
        )
    return out


def semantic_compare_observations(
    *,
    backend: VisionBackendAdapter,
    category: AssetCategory,
    observations: list[StoredObservation],
    deterministic_diffs: list[DeterministicDiffItem],
    valid_views: list[str],
    geometry: GeometryInspectionResult | None = None,
    comparison: ReferenceComparisonSummary | None = None,
    max_retries: int = 2,
    cancel_event: threading.Event | None = None,
) -> tuple[Stage2ComparisonResponse, str, int, float, int, int, bool]:
    """Compare independent Stage 1 observations using text-only reasoning (zero image tokens)."""
    geo_summary = {}
    if geometry is not None:
        geo_summary = {
            "vertex_count": geometry.vertex_count,
            "triangle_count": geometry.triangle_count,
            "disconnected_components": geometry.disconnected_components,
            "small_floater_count": geometry.small_floater_count,
            "non_manifold_edge_count": geometry.non_manifold_edge_count,
            "watertight": geometry.watertight,
        }
    comp_summary = {}
    if comparison is not None:
        comp_summary = {
            "mean_silhouette_iou": comparison.mean_silhouette_iou,
            "mean_proportion_agreement": comparison.mean_proportion_agreement,
            "asymmetry": comparison.asymmetry.model_dump(),
            "per_view_iou": {v.view: round(v.silhouette_iou, 3) for v in comparison.views},
        }

    payload_txt = json.dumps(
        {
            "category": category.value,
            "valid_views": valid_views,
            "geometry_metrics": geo_summary,
            "silhouette_comparison": comp_summary,
            "stage2a_deterministic_diffs": [d.model_dump() for d in deterministic_diffs],
            "stage1_independent_observations": _compact_obs_for_diff(observations),
        },
        indent=2,
    )
    user_prompt = (
        f"Compare the independent Stage 1 observations below for this {category.value.upper()} asset.\n"
        "Specifically check for:\n"
        "- missing_component\n"
        "- extra_or_duplicated_component / unintentional_symmetry (e.g., an asymmetric feature present on one reference side appearing on BOTH clay sides)\n"
        "- lost_intentional_asymmetry\n"
        "- fused_geometry (e.g., distinct separated fingers/claws/prongs becoming fused)\n"
        "- lost_surface_detail (e.g., sharp plank grooves, seams, ridges, scales, or facial relief smoothed out)\n"
        "- anatomical_deficiency / facial_features / incorrect_proportion / incorrect_placement\n"
        "Ignore preserved intentional asymmetry and ignore color/material differences on untextured clay.\n"
        "IMPORTANT: Every suspected finding with bbox_2d_norm MUST have a concrete region_label (never 'Global') "
        f"and an explicit view_name in {valid_views}. Use 'multi_view' ONLY when bbox_2d_norm is null.\n"
        "Use exact categories above and include 'evidence_sources' listing which observations/views support each finding.\n"
        "If reference and clay geometry genuinely agree, return \"suspected_findings\": [].\n\n"
        f"{payload_txt}"
    )
    schema = _build_stage2_schema(valid_views)

    last_err: Exception | None = None
    retries = 0
    gfb = False
    raw = ""
    t0 = time.monotonic()
    for attempt in range(max_retries + 1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Stage 2 comparison cancelled.")
        p_try = user_prompt
        if attempt > 0:
            retries = attempt
            p_try += f"\n\nPrevious response failed strict validation ({last_err}). Output ONLY valid JSON."
        try:
            raw = backend.analyze_text(
                _STAGE2_SYSTEM,
                p_try,
                json_schema=schema,
                max_tokens=2048,
                temperature=0.1 if attempt == 0 else 0.0,
                cancel_event=cancel_event,
            )
            data = _extract_json_dict(raw)
            parsed = Stage2ComparisonResponse.model_validate(data)
            allowed = {v.lower() for v in valid_views}
            for idx, sf in enumerate(parsed.suspected_findings):
                if sf.bbox_2d_norm is not None and sf.view_name not in allowed:
                    raise VisionMalformedOutputError(f"Finding #{idx + 1} invalid view_name '{sf.view_name}' for bbox.")
                if sf.view_name not in allowed and sf.view_name != "multi_view":
                    raise VisionMalformedOutputError(f"Finding #{idx + 1} invalid view_name '{sf.view_name}'.")
            for idx, rr in enumerate(parsed.regions_of_interest):
                if rr.view_name not in allowed:
                    raise VisionMalformedOutputError(f"Region #{idx + 1} invalid view_name '{rr.view_name}'.")
            usage = getattr(backend, "last_usage", None) or {}
            gfb = bool(usage.get("grammar_fallback_used", False))
            return (
                parsed,
                raw,
                retries,
                round(time.monotonic() - t0, 3),
                int(usage.get("prompt_tokens", 0) or 0),
                int(usage.get("completion_tokens", 0) or 0),
                gfb,
            )
        except (VisionOOMError, VisionCancelledError):
            raise
        except (VisionMalformedOutputError, ValidationError) as exc:
            last_err = exc
            logger.warning("Stage 2 malformed output (attempt %d/%d): %s", attempt + 1, max_retries + 1, exc)

    raise VisionMalformedOutputError(f"Stage 2 structured comparison failed: {last_err}")


# ---------------------------------------------------------------------------
# Stage 3 — Targeted Non-Leading Verification, Dedup & 3D Projection
# ---------------------------------------------------------------------------

_VERIFY_SYSTEM = (
    "You are an objective QA verifier deciding whether a suspected 3D geometry discrepancy "
    "is truly supported by INDEPENDENT, neutral visual observations and deterministic metrics. "
    "You must REJECT suspected findings that are contradicted by the neutral close-up observations "
    "or that are merely color/material/lighting differences. Classify as:\n"
    "- 'confirmed': clearly supported by independent ref vs clay observations and/or deterministic geometry.\n"
    "- 'probable': strongly supported by observations with minor uncertainty.\n"
    "- 'uncertain': visibility, occlusion, or conflicting evidence prevents certainty.\n"
    "- 'rejected': contradicted by neutral close-up observations or not a real geometric defect.\n"
    "Respond ONLY with valid JSON matching the schema."
)


def _crop_to_full_bbox(crop_box: list[float], local_bbox: list[float]) -> list[float]:
    cx0, cy0, cx1, cy1 = crop_box
    cw = max(cx1 - cx0, 1e-4)
    ch = max(cy1 - cy0, 1e-4)
    return [
        round(max(0.0, min(1.0, cx0 + local_bbox[0] * cw)), 4),
        round(max(0.0, min(1.0, cy0 + local_bbox[1] * ch)), 4),
        round(max(0.0, min(1.0, cx0 + local_bbox[2] * cw)), 4),
        round(max(0.0, min(1.0, cy0 + local_bbox[3] * ch)), 4),
    ]


def _canonical_dedup_key(f: InspectionFinding) -> tuple[str, str]:
    cat_norm = f.category.lower()
    if cat_norm in ("extra_or_duplicated_component", "asymmetry_duplication", "unintentional_symmetry"):
        cat_norm = "asymmetry_duplication"
    elif cat_norm in ("missing_component", "missing_feature", "lost_intentional_asymmetry"):
        cat_norm = "missing_feature"
    elif cat_norm in ("fused_geometry", "hands_fingers"):
        cat_norm = "fused_geometry"
    elif cat_norm in ("lost_surface_detail", "surface_definition", "detail_loss"):
        cat_norm = "surface_definition"
    reg_toks = tuple(sorted(_tokens(f.region_label))[:3]) or (f.region_label.lower().strip(),)
    return (cat_norm, "_".join(reg_toks))


def _deduplicate_findings(findings: list[InspectionFinding]) -> list[InspectionFinding]:
    """Merge duplicate findings describing the same defect across multiple views/crops."""
    rank = {"confirmed": 4, "probable": 3, "uncertain": 2, "unverified": 1, "rejected": 0}
    sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "informational": 0}
    grouped: dict[tuple[str, str], InspectionFinding] = {}
    for f in findings:
        k = _canonical_dedup_key(f)
        existing = grouped.get(k)
        if existing is None:
            grouped[k] = f
            continue
        # Keep stronger verification status, then severity, then localized face count
        f_score = (rank.get(f.verification_status, 0), sev_rank.get(f.severity.value, 0), len(f.affected_face_indices), f.confidence)
        e_score = (rank.get(existing.verification_status, 0), sev_rank.get(existing.severity.value, 0), len(existing.affected_face_indices), existing.confidence)
        winner, loser = (f, existing) if f_score > e_score else (existing, f)
        merged_ev = list(dict.fromkeys(winner.supporting_evidence + loser.supporting_evidence))[:8]
        merged_prov = list(dict.fromkeys(winner.evidence_provenance + loser.evidence_provenance))[:10]
        winner.supporting_evidence = merged_ev
        winner.evidence_provenance = merged_prov
        grouped[k] = winner
    return list(grouped.values())


def _is_significant(sf: SuspectedFinding) -> bool:
    return sf.severity in ("critical", "high", "medium") or sf.category.lower() in _SIGNIFICANT_DEFECT_CATEGORIES


def run_observe_then_compare(
    *,
    backend: VisionBackendAdapter,
    entry: LocalModelEntry,
    models_dir: Path,
    category: AssetCategory,
    reference_paths: dict[str, Path],
    render_result: InspectionRenderResult,
    mesh_path: Path | None = None,
    geometry_summary: GeometryInspectionResult | None = None,
    comparison: ReferenceComparisonSummary | None = None,
    blender_executable: str = "",
    cache_dir: Path | None = None,
    gpu_manager: GpuResourceManager | None = None,
    enable_closeup_renders: bool = False,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> ObserveCompareOutcome:
    """Execute the full 3-stage Observe-Then-Compare local AI inspection pipeline."""
    if render_result is None:
        raise ValueError("Standardized Blender renders are required before Observe-Then-Compare inspection.")

    # Coordinate sequential GPU VRAM residency
    if gpu_manager is not None:
        ok, msg, _unloaded = gpu_manager.ensure_capacity_for(
            "vision",
            required_vram_mb=entry.estimated_vram_gb * 1024.0,
            prefer_sequential=True,
        )
        if not ok:
            raise VisionOOMError(msg)

    load_s = 0.0
    try:
        if not backend.is_model_loaded(entry.model_id):
            if progress_cb:
                progress_cb(f"Loading local vision model ({entry.model_id})…")
            load_res = backend.load_model(entry, models_dir)
            load_s = float(load_res.get("load_seconds", 0.0))
        if gpu_manager is not None:
            vs = gpu_manager.query_vram()
            gpu_manager.mark_loaded(
                "vision",
                entry.model_id,
                backend_id=backend.backend_id,
                estimated_vram_mb=entry.estimated_vram_gb * 1024.0,
                measured_vram_mb=vs.used_mb if vs.available else 0.0,
            )
    except VisionOOMError:
        if gpu_manager is not None:
            gpu_manager.handle_oom("vision")
        raise

    obs_cache = ObservationCache(cache_dir)
    total_prompt_tok = 0
    total_comp_tok = 0
    total_retries = 0
    any_gfb = False

    # Prepare canonical orthographic view list present in BOTH refs and clay renders
    render_views_used = [v for v in ("front", "back", "left", "right") if render_result.get_pass(v, "clay") is not None]
    if not render_views_used:
        render_views_used = list(render_result.views)

    # ------------------------------------------------------------------
    # STAGE 1 — Independent single-image observations (global + regional)
    # ------------------------------------------------------------------
    t1_0 = time.monotonic()
    observations: list[StoredObservation] = []

    obs_tasks: list[tuple[str, str, Literal["reference", "clay", "regional_ref_crop", "regional_clay_crop"], Path, list[float] | None]] = []
    for v in render_views_used:
        rp = reference_paths.get(v)
        cp = render_result.get_pass(v, "clay")
        if rp and rp.exists():
            obs_tasks.append((v, "full_view", "reference", rp, None))
        if cp and cp.exists():
            obs_tasks.append((v, "full_view", "clay", cp, None))

    # Generalizable regional crops (if cache_dir supplied use it, else temp beside render_result)
    crops_dir = (cache_dir / "regional_crops") if cache_dir else (render_result.output_dir / "_regional_crops")
    crop_specs: list[RegionalCropSpec] = propose_regional_inspection_crops(
        category=category,
        reference_paths=reference_paths,
        render_result=render_result,
        output_dir=crops_dir,
        comparison=comparison,
    )
    for cs in crop_specs:
        if cs.ref_crop_path and cs.ref_crop_path.exists():
            obs_tasks.append((cs.view_name, cs.region_label, "regional_ref_crop", cs.ref_crop_path, cs.crop_bbox_norm_render))
        if cs.clay_crop_path.exists():
            obs_tasks.append((cs.view_name, cs.region_label, "regional_clay_crop", cs.clay_crop_path, cs.crop_bbox_norm_render))

    for idx, (vname, reg_ctx, role, img_p, crop_box) in enumerate(obs_tasks, start=1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Observe-Then-Compare cancelled during Stage 1.")
        if progress_cb:
            progress_cb(f"Stage 1/3 Observing ({idx}/{len(obs_tasks)}): {vname} {role} [{reg_ctx}]…")
        st_obs, r_used, gfb = observe_single_image(
            backend=backend,
            cache=obs_cache,
            model_id=entry.model_id,
            image_path=img_p,
            category=category,
            image_role=role,
            view_name=vname,
            region_context=reg_ctx,
            crop_bbox_norm_render=crop_box,
            max_retries=1,
            cancel_event=cancel_event,
        )
        observations.append(st_obs)
        total_prompt_tok += st_obs.prompt_tokens
        total_comp_tok += st_obs.completion_tokens
        total_retries += r_used
        any_gfb = any_gfb or gfb

    stage1_s = round(time.monotonic() - t1_0, 3)

    # ------------------------------------------------------------------
    # STAGE 2 — Deterministic diff (2A) + text-only semantic diff (2B)
    # ------------------------------------------------------------------
    t2_0 = time.monotonic()
    if progress_cb:
        progress_cb("Stage 2/3 Comparing independent observations…")

    det_diffs = deterministic_compare_observations(observations, geometry=geometry_summary)
    sem_res, raw_stage2, s2_retries, _s2_inf, s2_pt, s2_ct, s2_gfb = semantic_compare_observations(
        backend=backend,
        category=category,
        observations=observations,
        deterministic_diffs=det_diffs,
        valid_views=render_views_used,
        geometry=geometry_summary,
        comparison=comparison,
        max_retries=2,
        cancel_event=cancel_event,
    )
    total_prompt_tok += s2_pt
    total_comp_tok += s2_ct
    total_retries += s2_retries
    any_gfb = any_gfb or s2_gfb

    # Seed any high-priority Stage 2A deterministic structural diffs that semantic stage omitted
    suspected: list[SuspectedFinding] = list(sem_res.suspected_findings)
    sem_keys = [(_tokens(sf.region_label) | _tokens(sf.description)) for sf in suspected]
    for dd in det_diffs:
        if dd.kind in ("intentional_asymmetry_preserved",):
            continue
        if dd.kind in ("unintentional_symmetry", "lost_intentional_asymmetry", "fused_geometry", "missing_component", "extra_or_duplicated_component"):
            ftoks = _tokens(dd.feature_name)
            already = any(len(ftoks & sk) >= 1 for sk in sem_keys)
            if not already:
                suspected.append(
                    SuspectedFinding(
                        category=dd.kind,
                        region_label=dd.feature_name,
                        view_name=dd.view_name if dd.view_name in render_views_used else render_views_used[0],
                        region_context=dd.region_context,
                        description=dd.description,
                        severity=dd.severity,
                        confidence=0.72,
                        bbox_2d_norm=dd.bbox_2d_norm_local,
                        supporting_evidence=list(dd.evidence),
                        evidence_sources=["stage2a_deterministic"],
                        recommended_correction="",
                        suggested_blender_tool="",
                    )
                )
    stage2_s = round(time.monotonic() - t2_0, 3)

    # ------------------------------------------------------------------
    # STAGE 3 — Targeted non-leading verification, dedup & 3D projection
    # ------------------------------------------------------------------
    t3_0 = time.monotonic()
    verified_findings: list[InspectionFinding] = []
    ver_records: list[VerificationRecord] = []
    mesh_ver = geometry_summary.mesh_sha256[:12] if geometry_summary else ""
    verify_dir = (cache_dir / "verify_crops") if cache_dir else (render_result.output_dir / "_verify_crops")

    def _find_crop_box_for(vname: str, region_ctx: str) -> list[float] | None:
        if region_ctx == "full_view":
            return None
        for cs in crop_specs:
            if cs.view_name == vname and (cs.region_label.lower() == region_ctx.lower() or region_ctx.lower() in cs.region_label.lower()):
                return cs.crop_bbox_norm_render
        return None

    for s_idx, sf in enumerate(suspected, start=1):
        if cancel_event and cancel_event.is_set():
            raise VisionCancelledError("Observe-Then-Compare cancelled during Stage 3.")
        vname = sf.view_name
        is_single_view = vname in render_views_used
        base_crop_box = _find_crop_box_for(vname, sf.region_context) if is_single_view else None
        local_bbox = _normalize_bbox(sf.bbox_2d_norm) if is_single_view else None
        full_bbox: list[float] | None = None
        if local_bbox is not None:
            full_bbox = _crop_to_full_bbox(base_crop_box, local_bbox) if base_crop_box is not None else local_bbox

        # Depth-aware 3D projection BEFORE verification so Blender close-up can target actual 3D bounds
        fidx: list[int] = []
        vidx: list[int] = []
        g_bounds = None
        b_bounds = None
        if is_single_view and full_bbox is not None and mesh_path is not None and mesh_path.exists():
            dp = render_result.get_pass(vname, "depth")
            fidx, vidx, g_bounds, b_bounds, _pc = project_bbox_to_3d_surface(
                mesh_path,
                render_result.cameras_json_path,
                vname,
                full_bbox,
                depth_png_path=dp,
            )

        provenance = list(dict.fromkeys(["stage1_isolated_observation"] + list(sf.evidence_sources or ["stage2b_semantic"])))
        clay_v_path = ""
        ref_v_path = ""
        ver_status: VerificationStatus = "probable"
        ver_rationale = "Low-severity observation retained without additional close-up re-observation."
        ver_method = "deterministic_cross_check"
        adj_sev = sf.severity
        adj_conf = sf.confidence
        adj_desc = sf.description

        # Verify significant suspected findings using independent non-leading single-image close-ups
        if is_single_view and _is_significant(sf):
            if progress_cb:
                progress_cb(f"Stage 3/3 Verifying ({s_idx}/{len(suspected)}): {sf.region_label} ({vname})…")
            clay_src = render_result.get_pass(vname, "clay")
            ref_src = reference_paths.get(vname)
            v_clay_img: Path | None = None
            v_ref_img: Path | None = None

            # Genuine higher-res Blender close-up when enabled and 3D bounds are localized
            if (
                enable_closeup_renders
                and blender_executable
                and Path(blender_executable).exists()
                and mesh_path is not None
                and b_bounds is not None
                and cache_dir is not None
            ):
                try:
                    cu = render_region_closeup_for_mesh(
                        mesh_path=mesh_path,
                        blender_executable=blender_executable,
                        cache_root=cache_dir / "closeup_renders",
                        region_id=f"ver_{s_idx}_{vname}",
                        bbox_min_blender=b_bounds[0],
                        bbox_max_blender=b_bounds[1],
                        views=[vname],
                        passes=["clay"],
                        resolution=1024,
                        margin=1.45,
                    )
                    v_clay_img = cu.get_pass(vname, "clay")
                    if v_clay_img is not None:
                        ver_method = "closeup_render_reobserve"
                        provenance.append("stage3_blender_closeup_1024")
                except Exception as exc:
                    logger.warning("Stage 3 Blender close-up skipped (%s); falling back to native crop.", exc)

            # Fallback: native 1024px crop around localized bbox or full view
            if v_clay_img is None and clay_src is not None and clay_src.exists():
                pad_box = (
                    [
                        max(0.0, full_bbox[0] - 0.08),
                        max(0.0, full_bbox[1] - 0.08),
                        min(1.0, full_bbox[2] + 0.08),
                        min(1.0, full_bbox[3] + 0.08),
                    ]
                    if full_bbox is not None
                    else [0.0, 0.0, 1.0, 1.0]
                )
                v_clay_img = _save_crop(clay_src, pad_box, verify_dir / f"v{s_idx}_{vname}_clay.png")
                if ref_src is not None and ref_src.exists():
                    v_ref_img = _save_crop(ref_src, pad_box, verify_dir / f"v{s_idx}_{vname}_ref.png")
                ver_method = "native_crop_reobserve"
                provenance.append("stage3_native_crop_reobserve")
            elif v_ref_img is None and ref_src is not None and ref_src.exists():
                pad_box = (
                    [
                        max(0.0, full_bbox[0] - 0.08),
                        max(0.0, full_bbox[1] - 0.08),
                        min(1.0, full_bbox[2] + 0.08),
                        min(1.0, full_bbox[3] + 0.08),
                    ]
                    if full_bbox is not None
                    else [0.0, 0.0, 1.0, 1.0]
                )
                v_ref_img = _save_crop(ref_src, pad_box, verify_dir / f"v{s_idx}_{vname}_ref.png")

            clay_v_path = str(v_clay_img) if v_clay_img else ""
            ref_v_path = str(v_ref_img) if v_ref_img else ""

            neutral_prompt = (
                f"Neutral close-up observation for a {category.value.upper()} asset region ({sf.region_label}, {vname.upper()}).\n"
                "Describe ONLY the actual 3D geometric features, separation, grooves, seams, counts, "
                "and any raised emblems visible inside this single close-up image. Do NOT assume any defect exists. "
                "Ignore missing color or paint if this is an untextured clay render."
            )
            c_ver_obs = None
            r_ver_obs = None
            if v_clay_img is not None:
                c_ver_obs, r1, g1 = observe_single_image(
                    backend=backend,
                    cache=obs_cache,
                    model_id=entry.model_id,
                    image_path=v_clay_img,
                    category=category,
                    image_role="regional_clay_crop",
                    view_name=vname,
                    region_context=f"verify:{sf.region_label}",
                    max_retries=1,
                    cancel_event=cancel_event,
                    prompt_override=neutral_prompt,
                    prompt_version=VERIFY_PROMPT_VERSION,
                )
                total_prompt_tok += c_ver_obs.prompt_tokens
                total_comp_tok += c_ver_obs.completion_tokens
                total_retries += r1
                any_gfb = any_gfb or g1
            if v_ref_img is not None:
                r_ver_obs, r2, g2 = observe_single_image(
                    backend=backend,
                    cache=obs_cache,
                    model_id=entry.model_id,
                    image_path=v_ref_img,
                    category=category,
                    image_role="regional_ref_crop",
                    view_name=vname,
                    region_context=f"verify:{sf.region_label}",
                    max_retries=1,
                    cancel_event=cancel_event,
                    prompt_override=neutral_prompt,
                    prompt_version=VERIFY_PROMPT_VERSION,
                )
                total_prompt_tok += r_ver_obs.prompt_tokens
                total_comp_tok += r_ver_obs.completion_tokens
                total_retries += r2
                any_gfb = any_gfb or g2

            # Text-only impartial verdict cross-checking neutral close-up obs + deterministic geometry
            v_payload = {
                "suspected_finding": sf.model_dump(),
                "neutral_ref_closeup_observation": r_ver_obs.observation.model_dump() if r_ver_obs else None,
                "neutral_clay_closeup_observation": c_ver_obs.observation.model_dump() if c_ver_obs else None,
                "deterministic_diffs_for_view": [d.model_dump() for d in det_diffs if d.view_name == vname],
                "geometry_metrics": {
                    "small_floater_count": geometry_summary.small_floater_count if geometry_summary else None,
                    "non_manifold_edge_count": geometry_summary.non_manifold_edge_count if geometry_summary else None,
                },
                "silhouette_iou_for_view": (
                    next((round(v.silhouette_iou, 3) for v in comparison.views if v.view == vname), None)
                    if comparison else None
                ),
            }
            v_prompt = (
                "Evaluate whether this suspected geometry finding is actually supported by the neutral close-up observations "
                "and deterministic metrics below. REJECT it if contradicted by the neutral clay/ref close-up observations "
                "or if it is only a color/texture/shadow artifact. Output ONLY valid JSON matching the schema.\n\n"
                + json.dumps(v_payload, indent=2)
            )
            try:
                raw_v = backend.analyze_text(
                    _VERIFY_SYSTEM,
                    v_prompt,
                    json_schema=VerificationVerdictResponse.model_json_schema(),
                    max_tokens=512,
                    temperature=0.0,
                    cancel_event=cancel_event,
                )
                verdict = VerificationVerdictResponse.model_validate(_extract_json_dict(raw_v))
                vu = getattr(backend, "last_usage", None) or {}
                total_prompt_tok += int(vu.get("prompt_tokens", 0) or 0)
                total_comp_tok += int(vu.get("completion_tokens", 0) or 0)
                ver_status = verdict.verdict
                ver_rationale = verdict.rationale
                adj_sev = verdict.adjusted_severity
                adj_conf = verdict.adjusted_confidence
                if verdict.updated_description.strip():
                    adj_desc = verdict.updated_description.strip()
            except (VisionOOMError, VisionCancelledError):
                raise
            except Exception as exc:
                logger.warning("Stage 3 verdict parse failed for %s; marking uncertain: %s", sf.region_label, exc)
                ver_status = "uncertain"
                ver_rationale = f"Verification verdict unavailable ({exc}); retained as uncertain."

        # Record full audit trail (including rejected false positives)
        ver_records.append(
            VerificationRecord(
                finding_region=sf.region_label,
                finding_category=sf.category,
                view_name=vname,
                initial_severity=sf.severity,
                initial_description=sf.description,
                verdict=ver_status,
                rationale=ver_rationale,
                verification_method=ver_method,
                clay_crop_path=clay_v_path,
                ref_crop_path=ref_v_path,
                promoted_to_report=(ver_status != "rejected"),
                evidence_provenance=provenance,
            )
        )

        if ver_status == "rejected":
            continue

        ren_p = render_result.get_pass(vname, "clay") if is_single_view else None
        ref_p = reference_paths.get(vname) if is_single_view else None
        tool = sf.suggested_blender_tool if sf.suggested_blender_tool in _ALLOWED_SUGGESTED_TOOLS else ""
        verified_findings.append(
            InspectionFinding(
                category=sf.category,
                region_label=sf.region_label,
                description=adj_desc,
                severity=FindingSeverity(adj_sev),
                confidence=round(float(adj_conf), 3),
                source_type=FindingSourceType.AI_VISUAL_INFERENCE,
                detection_method=f"observe_compare:{entry.model_id}",
                confirmed_defect=(ver_status == "confirmed"),
                insufficient_evidence=(ver_status == "uncertain" or sf.insufficient_evidence),
                supporting_evidence=list(sf.supporting_evidence) + [f"Verification ({ver_status}): {ver_rationale}"],
                relevant_reference_image=ref_v_path or (str(ref_p) if ref_p else ""),
                relevant_rendered_view=clay_v_path or (str(ren_p) if ren_p else ""),
                view_name=vname,
                bbox_2d_norm=full_bbox,
                affected_face_indices=fidx[:500],
                affected_vertex_indices=vidx[:500],
                focus_bounds_gltf=g_bounds,
                recommended_correction=sf.recommended_correction,
                suggested_blender_tool=tool,
                verification_status=ver_status,
                evidence_provenance=provenance,
            )
        )

    final_findings = _deduplicate_findings(verified_findings)

    # Convert Stage 2 regions_of_interest with 3D depth-aware projection
    regions: list[AssetRegion] = []
    for rr in sem_res.regions_of_interest:
        if rr.view_name not in render_views_used:
            continue
        bbox = _normalize_bbox(rr.bbox_2d_norm)
        if bbox is None:
            continue
        fidx = []
        vidx = []
        g_bounds = None
        b_bounds = None
        conf = 0.6
        if mesh_path is not None and mesh_path.exists():
            dp = render_result.get_pass(rr.view_name, "depth")
            fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                mesh_path,
                render_result.cameras_json_path,
                rr.view_name,
                bbox,
                depth_png_path=dp,
            )
        regions.append(
            AssetRegion(
                label=rr.label,
                detection_method="observe_compare_region",
                source_views=[rr.view_name],
                bboxes_2d={rr.view_name: bbox},
                associated_face_indices=fidx[:2000],
                associated_vertex_indices=vidx[:2000],
                bounds_3d_gltf=g_bounds,
                bounds_3d_blender=b_bounds,
                localization_confidence=conf,
                mesh_version_id=mesh_ver,
                suitable_for_regional_reconstruction=rr.suitable_for_regional_reconstruction,
                reconstruction_rationale=rr.rationale,
            )
        )

    stage3_s = round(time.monotonic() - t3_0, 3)

    peak_vram = None
    if gpu_manager is not None:
        vs = gpu_manager.query_vram()
        if vs.available:
            peak_vram = vs.used_mb
    mem_fn = getattr(backend, "process_memory_mb", None)
    peak_ram = mem_fn() if callable(mem_fn) else None

    return ObserveCompareOutcome(
        model_id=entry.model_id,
        backend_id=backend.backend_id,
        summary=sem_res.summary,
        completeness_label=sem_res.facial_or_primary_completeness,
        findings=final_findings,
        regions=regions,
        observations=observations,
        deterministic_diffs=det_diffs,
        verification_records=ver_records,
        load_seconds=load_s,
        stage1_seconds=stage1_s,
        stage2_seconds=stage2_s,
        stage3_seconds=stage3_s,
        inference_seconds=round(stage1_s + stage2_s + stage3_s, 3),
        cache_hits=obs_cache.hits,
        cache_misses=obs_cache.misses,
        prompt_tokens=total_prompt_tok,
        completion_tokens=total_comp_tok,
        retries_used=total_retries,
        grammar_fallback_used=any_gfb,
        peak_vram_mb=peak_vram,
        peak_ram_mb=peak_ram,
        raw_stage2_response=raw_stage2,
    )
