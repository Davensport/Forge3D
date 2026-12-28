"""Local autonomous object understanding & semantic planning engine (D12 offline).

Uses installed Qwen3-VL-8B-Instruct-GGUF via LlamaCppVisionBackend sequentially when
available (strictly zero filename leakage — images are labeled purely by canonical view
index!), fused with deterministic 3D scaffold geometry analysis (`identifier.py`).

Unloads the VLM cleanly inside `finally:` before any downstream GPU stage runs.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from forge3d.components.decomposition import build_recursive_hierarchy
from forge3d.components.identifier import identify_asset_components
from forge3d.components.schemas import (
    ComponentDetectionReport,
    ConstructionDetailLevel,
    ObjectUnderstandingPlan,
    QualityPriority,
)
from forge3d.components.strategy_engine import allocate_hierarchy_budgets_and_strategies
from forge3d.core.models import AssetCategory
from forge3d.hardware.gpu_manager import GpuResourceManager
from forge3d.models.catalog import get_model_entry
from forge3d.vision.backends.llamacpp_backend import (
    LlamaCppVisionBackend,
    build_multimodal_messages,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an offline 3D asset decomposition analyzer inside Forge3D. "
    "Inspect the provided orthographic reference views of a single 3D object and describe its "
    "physical construction components accurately. Do not invent components you cannot see. "
    "Respond ONLY with a single valid JSON object matching the schema requested."
)

_USER_PROMPT_TEMPLATE = """Analyze the object shown in these canonical orthographic reference views.
Return strictly JSON with this shape:
{
  "object_class": "short generic class name (e.g. wheeled cart, workbench, sword, treasure chest, lantern)",
  "description": "1 sentence factual description of structure and materials",
  "components": [
    {
      "name": "human name",
      "role": "short role tag (wheel, axle, handle, cargo_body, frame, drawer, bottle, mortar, book, scroll, candleholder, lid, lock, blade, crossguard, grip, pommel, gemstone, bracket, spoke, rivet, plank, other)",
      "parent": "parent component name or empty string",
      "count": 1,
      "material": "wood|forged_iron|brushed_steel|brass_gold|leather|stone|parchment|glass_transparent|liquid_colored|gemstone_faceted|other",
      "articulation": "none|rotational_axle|hinge|linear_slide|removable|equipment_grip",
      "repeated": false,
      "symmetric": false,
      "subcomponents": ["optional child part names, e.g. rim, tire, hub, spokes, rivets"]
    }
  ],
  "estimated_spoke_count": 0
}
Keep JSON concise and factual. Set estimated_spoke_count to the exact integer count of spokes if a spoked wheel is visible, else 0."""


def _strip_think_and_parse_json(raw_text: str) -> dict[str, Any] | None:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _resolve_qwen3_vl_entry(models_dir: Path | None) -> tuple[Any, Path] | None:
    if models_dir is None:
        return None
    mdir = Path(models_dir)
    entry = get_model_entry("qwen3-vl-8b-gguf-q8")
    if entry is None:
        return None
    tdir = entry.model_dir(mdir)
    ckpt = tdir / entry.checkpoint_rel_path
    if not ckpt.exists():
        return None
    has_mmproj = any((tdir / f.rel_path).exists() for f in entry.files if "mmproj" in f.rel_path.lower())
    if not has_mmproj:
        return None
    return entry, mdir


def run_vlm_object_understanding(
    reference_paths: dict[str, Path],
    *,
    models_dir: Path | None,
    llama_server_path: str | Path = "",
    gpu_manager: GpuResourceManager | None = None,
    max_views: int = 4,
) -> dict[str, Any]:
    """Run local Qwen3-VL-8B object understanding with zero filename leakage & guaranteed unload."""
    resolved = _resolve_qwen3_vl_entry(models_dir)
    if resolved is None:
        return {"ok": False, "reason": "Qwen3-VL-8B-Instruct-GGUF not installed locally."}
    entry, mdir = resolved
    backend = LlamaCppVisionBackend(server_executable=llama_server_path, context_size=16384)
    exe = backend._resolve_server_exe(mdir)
    if exe is None:
        return {"ok": False, "reason": "llama-server.exe not found locally."}

    # Order views canonically and NEVER pass original filenames to VLM!
    order = ["front", "left", "back", "right", "top", "bottom"]
    labeled: list[tuple[str, Path]] = []
    for vn in order:
        p = reference_paths.get(vn)
        if p and Path(p).exists():
            labeled.append((f"View {len(labeled) + 1} ({vn} orthographic)", Path(p).resolve()))
        if len(labeled) >= max_views:
            break
    if not labeled:
        return {"ok": False, "reason": "No reference images provided for VLM analysis."}

    gm = gpu_manager or GpuResourceManager()
    t0 = time.perf_counter()
    try:
        gm.ensure_capacity_for("vision", float(entry.estimated_vram_gb) * 1024.0)
        load_res = backend.load_model(entry, mdir, context_size=16384, startup_timeout=150.0)
        gm.mark_loaded(
            "vision",
            entry.model_id,
            backend_id=backend.backend_id,
            estimated_vram_mb=float(entry.estimated_vram_gb) * 1024.0,
            measured_vram_mb=float((load_res or {}).get("vram_allocated_mb", 0.0)),
        )
        raw_reply = ""
        parsed: dict[str, Any] | None = None
        for attempt in range(2):
            raw_reply = backend.analyze_images(
                labeled,
                _SYSTEM_PROMPT,
                _USER_PROMPT_TEMPLATE,
                temperature=0.05 if attempt == 0 else 0.0,
                max_tokens=1536,
                max_image_dim=768,
            )
            parsed = _strip_think_and_parse_json(raw_reply)
            if parsed is not None and isinstance(parsed.get("components"), list):
                break
        if parsed is None:
            return {
                "ok": False,
                "reason": "VLM returned non-JSON response after bounded retry.",
                "raw_excerpt": raw_reply[:300],
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
        return {
            "ok": True,
            "model_id": entry.model_id,
            "parsed": parsed,
            "views_analyzed": [lbl for lbl, _ in labeled],
            "usage": dict(backend.last_usage),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        logger.warning("Local Qwen3-VL object understanding skipped/failed: %s", exc)
        return {
            "ok": False,
            "reason": str(exc),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        try:
            backend.unload_model()
        except Exception:
            pass
        try:
            backend.shutdown()
        except Exception:
            pass
        gm.mark_unloaded("vision")


def _apply_vlm_hints_to_detection(
    detection: ComponentDetectionReport,
    vlm_parsed: dict[str, Any] | None,
) -> list[str]:
    """Conservatively fuse VLM semantic cues with verified 3D geometry detection (never override exact 3D bounds)."""
    notes: list[str] = []
    if not vlm_parsed:
        return notes
    # Cross-check spoke count if wheel candidate exists and geometric spoke count was inferred
    est_spokes = int(vlm_parsed.get("estimated_spoke_count") or 0)
    if 4 <= est_spokes <= 16:
        for cand in detection.candidates:
            if cand.role_tag == "wheel":
                ep = dict(cand.extra_params or {})
                geom_prov = str(ep.get("spoke_provenance", ""))
                geom_cnt = int(ep.get("spoke_count", 0))
                if geom_prov != "automatic_detected" or geom_cnt <= 0:
                    ep["spoke_count"] = est_spokes
                    ep["spoke_provenance"] = "automatic_detected"
                    cand.extra_params = ep
                    cand.evidence.append(f"vlm_estimated_spoke_count={est_spokes}")
                    notes.append(f"VLM resolved wheel spoke count={est_spokes}.")
                elif geom_cnt != est_spokes:
                    notes.append(
                        f"Cross-check: CV/geometry measured {geom_cnt} spokes vs VLM estimate {est_spokes} (kept CV measurement)."
                    )
    # Record matching VLM semantic evidence onto detected candidates
    vlm_comps = vlm_parsed.get("components") or []
    for cand in detection.candidates:
        for vc in vlm_comps:
            if not isinstance(vc, dict):
                continue
            v_role = str(vc.get("role", "")).lower().strip()
            if v_role and v_role == cand.role_tag.lower():
                cand.evidence.append(f"vlm_corroborated:{vc.get('name', v_role)}")
                if vc.get("material"):
                    cand.evidence.append(f"vlm_material_hint:{vc.get('material')}")
                break
    return notes


def analyze_object_for_component_first(
    scaffold_glb_path: str | Path,
    reference_paths: dict[str, Path],
    *,
    asset_category: AssetCategory = AssetCategory.PROP,
    construction_detail: ConstructionDetailLevel = "detailed",
    target_triangles: int = 70000,
    texture_resolution: int = 2048,
    quality_priority: QualityPriority = "balanced",
    enable_vlm: bool = True,
    vlm_parsed_override: dict[str, Any] | None = None,
    models_dir: Path | None = None,
    llama_server_path: str | Path = "",
    gpu_manager: GpuResourceManager | None = None,
    user_overrides: list[dict[str, Any]] | None = None,
    detail_overrides_by_key: dict[str, ConstructionDetailLevel] | None = None,
) -> tuple[ComponentDetectionReport, ObjectUnderstandingPlan]:
    """Run complete local object understanding -> recursive hierarchy -> strategy & budget plan."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    vlm_used = False
    vlm_model_id = ""
    vlm_summary = ""
    vlm_parsed: dict[str, Any] | None = vlm_parsed_override

    if vlm_parsed is not None:
        vlm_used = True
        vlm_model_id = "provided_local_vlm"
    elif enable_vlm and reference_paths:
        vlm_res = run_vlm_object_understanding(
            reference_paths,
            models_dir=models_dir,
            llama_server_path=llama_server_path,
            gpu_manager=gpu_manager,
        )
        if vlm_res.get("ok"):
            vlm_used = True
            vlm_model_id = str(vlm_res.get("model_id", "qwen3-vl-8b-gguf-q8"))
            vlm_parsed = vlm_res.get("parsed")
            vlm_summary = str((vlm_parsed or {}).get("description", ""))
        else:
            warnings.append(f"Local VLM unavailable ({vlm_res.get('reason', 'unknown')}); used deterministic 3D+CV analyzer.")

    detection = identify_asset_components(
        scaffold_glb_path,
        reference_paths=reference_paths,
        asset_category=asset_category,
        user_overrides=user_overrides,
    )
    fusion_notes = _apply_vlm_hints_to_detection(detection, vlm_parsed)
    warnings.extend(fusion_notes)
    warnings.extend(detection.warnings)

    obj_class = str((vlm_parsed or {}).get("object_class") or detection.detected_archetype.replace("_", " "))
    root_components = build_recursive_hierarchy(
        detection,
        construction_detail=construction_detail,
        detail_overrides_by_key=detail_overrides_by_key,
    )

    unique_bud, rendered_bud, bud_warnings = allocate_hierarchy_budgets_and_strategies(
        root_components,
        total_target_triangles=target_triangles,
        base_texture_resolution=texture_resolution,
        quality_priority=quality_priority,
        construction_detail=construction_detail,
    )
    warnings.extend(bud_warnings)

    d12_attr = {
        "detected_automatically": [
            c.candidate_key for c in detection.candidates if c.provenance == "automatic_detected"
        ],
        "inferred_automatically": [
            c.candidate_key for c in detection.candidates if c.provenance == "inferred"
        ],
        "user_provided": [
            c.candidate_key for c in detection.candidates if c.provenance == "user_defined"
        ],
        "vlm_used": [vlm_model_id] if vlm_used else [],
    }

    plan = ObjectUnderstandingPlan(
        object_class=obj_class,
        description=vlm_summary or detection.recommendation_reason,
        archetype=detection.detected_archetype,
        construction_detail=construction_detail,
        vlm_used=vlm_used,
        vlm_model_id=vlm_model_id,
        vlm_raw_summary=vlm_summary,
        root_components=root_components,
        warnings=warnings,
        d12_attribution=d12_attr,
        unique_triangle_budget=unique_bud,
        rendered_triangle_budget=rendered_bud,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
    return detection, plan
