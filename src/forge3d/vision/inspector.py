"""Structured local VLM inspection engine with strict Pydantic validation & bounded retries."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.inspection.regions import project_bbox_to_3d_surface
from forge3d.inspection.renderer import InspectionRenderResult
from forge3d.inspection.schemas import (
    AssetRegion,
    FindingSeverity,
    FindingSourceType,
    GeometryInspectionResult,
    InspectionFinding,
)
from forge3d.models.catalog import LocalModelEntry
from forge3d.vision.backends.base import (
    VisionBackendAdapter,
    VisionCancelledError,
    VisionMalformedOutputError,
    VisionOOMError,
)
from forge3d.vision.prompts import SYSTEM_PROMPT, build_inspection_user_prompt

logger = logging.getLogger(__name__)

_ALLOWED_SUGGESTED_TOOLS = {
    "",
    "sculpt_draw",
    "sculpt_grab",
    "voxel_remesh",
    "bevel_object",
    "subdivide_object",
    "decimate_object",
    "recalculate_normals",
    "separate_components",
    "mirror_modifier",
    "boolean_operation",
}


class RawVisionFinding(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    region_label: str = Field(default="Global", max_length=120)
    view_name: str = Field(default="front", max_length=40)
    description: str = Field(min_length=3, max_length=1500)
    severity: Literal["critical", "high", "medium", "low", "informational"] = "medium"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    bbox_2d_norm: list[float] | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    recommended_correction: str = Field(default="", max_length=800)
    suggested_blender_tool: str = Field(default="", max_length=64)


class RawVisionRegion(BaseModel):
    label: str = Field(min_length=1, max_length=120)
    view_name: str = Field(default="front", max_length=40)
    bbox_2d_norm: list[float] = Field(min_length=4, max_length=4)
    suitable_for_regional_reconstruction: bool = False
    rationale: str = ""


class VisionInspectionResponse(BaseModel):
    summary: str = ""
    facial_or_primary_completeness: Literal[
        "well_defined", "partial", "poor", "not_applicable", "uncertain"
    ] = "uncertain"
    findings: list[RawVisionFinding] = Field(default_factory=list)
    regions_of_interest: list[RawVisionRegion] = Field(default_factory=list)


@dataclass
class VisionInspectionOutcome:
    model_id: str
    backend_id: str
    summary: str = ""
    completeness_label: str = "uncertain"
    findings: list[InspectionFinding] = field(default_factory=list)
    regions: list[AssetRegion] = field(default_factory=list)
    load_seconds: float = 0.0
    inference_seconds: float = 0.0
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    grammar_fallback_used: bool = False
    retries_used: int = 0
    raw_response: str = ""


def parse_vision_json_response(raw_text: str) -> VisionInspectionResponse:
    """Strictly parse and Pydantic-validate VLM output; reject malformed responses cleanly."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise VisionMalformedOutputError("Vision model returned an empty response.")

    # Strip any accidental reasoning/thinking blocks before JSON extraction
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        raise VisionMalformedOutputError("Vision model returned only reasoning text without JSON output.")

    # Strip optional markdown code fences (```json ... ```)
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    # Extract outermost JSON object if extra prose surrounded it
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise VisionMalformedOutputError(f"Invalid JSON from vision model: {exc}") from exc

    if not isinstance(data, dict):
        raise VisionMalformedOutputError("Vision model response must be a JSON object.")

    try:
        return VisionInspectionResponse.model_validate(data)
    except ValidationError as exc:
        raise VisionMalformedOutputError(f"Vision model JSON failed schema validation: {exc}") from exc


def _normalize_bbox(bbox: list[float] | None) -> list[float] | None:
    if bbox is None or len(bbox) != 4:
        return None
    vals = [max(0.0, min(1.0, float(x))) for x in bbox]
    # Handle [x1, y1, x0, y0] ordering gracefully
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if (x1 - x0) < 0.02 or (y1 - y0) < 0.02:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


class VisionInspector:
    """Orchestrates safe, validated, retry-bounded local VLM visual inspection."""

    def __init__(self, backend: VisionBackendAdapter, max_retries: int = 2) -> None:
        self.backend = backend
        self.max_retries = max(0, int(max_retries))

    def request_cancel(self) -> None:
        self.backend.request_cancel()

    def inspect_asset(
        self,
        *,
        entry: LocalModelEntry,
        models_dir: Path,
        category: AssetCategory,
        reference_paths: dict[str, Path],
        render_result: InspectionRenderResult | None,
        mesh_path: Path | None = None,
        geometry_summary: GeometryInspectionResult | None = None,
        gpu_manager: GpuResourceManager | None = None,
        cancel_event: threading.Event | None = None,
        extra_images: list[tuple[str, Path]] | None = None,
    ) -> VisionInspectionOutcome:
        if render_result is None:
            raise ValueError("Standardized Blender renders are required before running AI vision inspection.")

        # Assemble labeled images: references first, then standardized clay renders (neutral, NO filenames leaked!)
        labeled_images: list[tuple[str, Path]] = []
        for view_key in ("front", "back", "left", "right", "three_quarter_front", "detail"):
            p = reference_paths.get(view_key)
            if p and p.exists():
                side_note = (
                    " (subject anatomical LEFT, +X)" if view_key == "left"
                    else (" (subject anatomical RIGHT, -X)" if view_key == "right" else "")
                )
                labeled_images.append((f"Reference image - {view_key.upper()}{side_note}", p))

        render_views_used: list[str] = []
        for view_key in ("front", "back", "left", "right", "front_left_3q", "front_right_3q"):
            cp = render_result.get_pass(view_key, "clay")
            if cp and cp.exists():
                side_note = (
                    " (subject anatomical LEFT, +X)" if view_key == "left"
                    else (" (subject anatomical RIGHT, -X)" if view_key == "right" else "")
                )
                labeled_images.append((f"3D clay render - {view_key.upper()}{side_note}", cp))
                render_views_used.append(view_key)

        if extra_images:
            labeled_images.extend(extra_images)

        if not labeled_images:
            raise ValueError("No reference or rendered images available for vision inspection.")

        # Coordinate GPU VRAM residency sequentially before loading VLM
        if gpu_manager is not None:
            ok, msg, _unloaded = gpu_manager.ensure_capacity_for(
                "vision",
                required_vram_mb=entry.estimated_vram_gb * 1024.0,
                prefer_sequential=True,
            )
            if not ok:
                raise VisionOOMError(msg)

        try:
            load_res = self.backend.load_model(entry, models_dir)
            load_s = float(load_res.get("load_seconds", 0.0))
            if gpu_manager is not None:
                v_snap = gpu_manager.query_vram()
                gpu_manager.mark_loaded(
                    "vision",
                    entry.model_id,
                    backend_id=self.backend.backend_id,
                    estimated_vram_mb=entry.estimated_vram_gb * 1024.0,
                    measured_vram_mb=v_snap.used_mb if v_snap.available else 0.0,
                )
        except VisionOOMError:
            if gpu_manager is not None:
                gpu_manager.handle_oom("vision")
            raise

        image_labels = [lbl for lbl, _p in labeled_images]
        user_prompt = build_inspection_user_prompt(category, image_labels, render_views_used)
        schema = VisionInspectionResponse.model_json_schema()

        last_err: Exception | None = None
        raw_text = ""
        parsed: VisionInspectionResponse | None = None
        retries = 0
        t_inf0 = time.monotonic()

        for attempt in range(self.max_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise VisionCancelledError("Vision inspection cancelled.")
            prompt_try = user_prompt
            if attempt > 0:
                retries = attempt
                prompt_try += (
                    "\n\nIMPORTANT: Your previous response could not be parsed as valid JSON. "
                    "Return ONLY the raw JSON object with no markdown prose."
                )
            try:
                raw_text = self.backend.analyze_images(
                    labeled_images,
                    SYSTEM_PROMPT,
                    prompt_try,
                    json_schema=schema,
                    max_tokens=2048,
                    temperature=0.1 if attempt == 0 else 0.0,
                    cancel_event=cancel_event,
                )
                parsed = parse_vision_json_response(raw_text)
                break
            except VisionOOMError:
                if gpu_manager is not None:
                    gpu_manager.handle_oom("vision")
                raise
            except VisionCancelledError:
                raise
            except VisionMalformedOutputError as exc:
                last_err = exc
                logger.warning("VLM malformed output (attempt %d/%d): %s", attempt + 1, self.max_retries + 1, exc)

        infer_s = round(time.monotonic() - t_inf0, 3)
        if parsed is None:
            raise VisionMalformedOutputError(
                f"Vision model failed to produce valid structured output after {self.max_retries + 1} attempts: {last_err}"
            )

        peak_vram: float | None = None
        if gpu_manager is not None:
            vs = gpu_manager.query_vram()
            if vs.available:
                peak_vram = vs.used_mb

        peak_ram: float | None = None
        mem_fn = getattr(self.backend, "process_memory_mb", None)
        if callable(mem_fn):
            peak_ram = mem_fn()

        usage = getattr(self.backend, "last_usage", None) or {}
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        comp_toks = int(usage.get("completion_tokens", 0) or 0)
        grammar_fb = bool(usage.get("grammar_fallback_used", False))

        # Convert validated raw findings -> InspectionFinding + depth-aware 3D localization
        mesh_ver = geometry_summary.mesh_sha256[:12] if geometry_summary else ""
        findings: list[InspectionFinding] = []
        for rf in parsed.findings:
            vname = rf.view_name if rf.view_name in render_views_used else (render_views_used[0] if render_views_used else "front")
            ren_p = render_result.get_pass(vname, "clay")
            ref_p = reference_paths.get(vname) or reference_paths.get("front")
            bbox = _normalize_bbox(rf.bbox_2d_norm)
            tool = rf.suggested_blender_tool if rf.suggested_blender_tool in _ALLOWED_SUGGESTED_TOOLS else ""

            fidx: list[int] = []
            vidx: list[int] = []
            g_bounds = None
            if bbox is not None and mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(vname, "depth")
                fidx, vidx, g_bounds, _b_bounds, _pc = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    vname,
                    bbox,
                    depth_png_path=dp,
                )

            findings.append(
                InspectionFinding(
                    category=rf.category,
                    region_label=rf.region_label,
                    description=rf.description,
                    severity=FindingSeverity(rf.severity),
                    confidence=rf.confidence,
                    source_type=FindingSourceType.AI_VISUAL_INFERENCE,
                    detection_method=f"vlm:{entry.model_id}",
                    confirmed_defect=False,
                    insufficient_evidence=rf.insufficient_evidence,
                    supporting_evidence=list(rf.supporting_evidence),
                    relevant_reference_image=str(ref_p) if ref_p else "",
                    relevant_rendered_view=str(ren_p) if ren_p else "",
                    view_name=vname,
                    bbox_2d_norm=bbox,
                    affected_face_indices=fidx[:500],
                    affected_vertex_indices=vidx[:500],
                    focus_bounds_gltf=g_bounds,
                    recommended_correction=rf.recommended_correction,
                    suggested_blender_tool=tool,
                )
            )

        regions: list[AssetRegion] = []
        for rr in parsed.regions_of_interest:
            bbox = _normalize_bbox(rr.bbox_2d_norm)
            if bbox is None:
                continue
            vname = rr.view_name if rr.view_name in render_views_used else (render_views_used[0] if render_views_used else "front")
            fidx = []
            vidx = []
            g_bounds = None
            b_bounds = None
            conf = 0.6
            if mesh_path is not None and mesh_path.exists():
                dp = render_result.get_pass(vname, "depth")
                fidx, vidx, g_bounds, b_bounds, conf = project_bbox_to_3d_surface(
                    mesh_path,
                    render_result.cameras_json_path,
                    vname,
                    bbox,
                    depth_png_path=dp,
                )
            regions.append(
                AssetRegion(
                    label=rr.label,
                    detection_method="vlm_bbox",
                    source_views=[vname],
                    bboxes_2d={vname: bbox},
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

        return VisionInspectionOutcome(
            model_id=entry.model_id,
            backend_id=self.backend.backend_id,
            summary=parsed.summary,
            completeness_label=parsed.facial_or_primary_completeness,
            findings=findings,
            regions=regions,
            load_seconds=load_s,
            inference_seconds=infer_s,
            peak_vram_mb=peak_vram,
            peak_ram_mb=peak_ram,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            grammar_fallback_used=grammar_fb,
            retries_used=retries,
            raw_response=raw_text,
        )
